import AVFoundation
import CoreAudio
import Foundation
import Speech

enum VoiceLanguage: String, CaseIterable, Sendable {
    case mandarin = "zh_CN", english = "en_US"

    var title: String { self == .mandarin ? "普通话" : "English (US)" }
    static let preference = "voiceLanguage"
    static func resolve(_ value: String?, bundled: Bool) -> Self {
        if let value, let language = Self(rawValue: value) { return language }
        return bundled ? .mandarin : .english
    }
    static var current: Self {
        resolve(UserDefaults.standard.string(forKey: preference), bundled: H200Worker.bundled)
    }
}

/// The microphone (or a file played at its own speed), always listening: what is being said, and where a sentence ends.
/// A sentence ends when it has been silent for `limit` ms and the recognizer's text has caught up with the last sound.
final class Ears {
    var limit = 200.0, early = 100.0                          // ms of silence that end a sentence; ms after which the recognizer gets a second of silence in one go: it works in blocks of about a second, and this completes the block at once
    var onWords: ((String) -> Void)?, onSentence: ((String, _ lastSound: Double, _ ended: Double) -> Void)?, onSound: ((AVAudioPCMBuffer, Double) -> Void)?
    var trace = false, local = true                           // local: the system's recognizer; else the sound goes to the server (`onPcm`), which does the rest
    var onPcm: ((Data, Double) -> Void)?
    nonisolated(unsafe) static var failNext = Int(num("micfails", 0))     // for a test
    private let q = DispatchQueue(label: "ears", qos: .userInteractive)
    private var feed: AsyncStream<AnalyzerInput>.Continuation?, analyzer: SpeechAnalyzer?, format: AVAudioFormat?, conv: AVAudioConverter?
    private var floor = -60.0, talking = false, loud = 0, lastSound = 0.0, heard = 0.0, t0 = 0.0          // times in ms: of the clock, `heard` of audio
    private var finals: [(String, Double, Double)] = [], early_: [(String, Double, Double)] = [], cut = 0.0   // pieces of text with their audio times; what starts before `cut` was handed out
    private var covered = 0.0, pushed = -1.0, pushedAt = 0.0, textAt = 0.0                                    // audio time the text reaches; the sound the silence was pushed for, and when

    private var generation = 0, mandarin = false
    func start(file: URL? = nil, language: VoiceLanguage = .current) async throws {
        if !local { format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true); try listen(file); return }
        mandarin = language == .mandarin
        guard let loc = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: language.rawValue)) else { throw NSError(domain: "Unsupported voice language " + language.rawValue, code: 1) }
        let t = SpeechTranscriber(locale: loc, transcriptionOptions: [], reportingOptions: [.volatileResults, .fastResults], attributeOptions: [.audioTimeRange])
        if let r = try await AssetInventory.assetInstallationRequest(supporting: [t]) { print("installing the system's speech model"); try await r.downloadAndInstall() }
        let a = SpeechAnalyzer(modules: [t], options: .init(priority: .userInitiated, modelRetention: .processLifetime)); analyzer = a
        guard let f = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [t]) else { throw NSError(domain: "no audio format", code: 1) }; format = f; try await a.prepareToAnalyze(in: f)
        let (s, c) = AsyncStream<AnalyzerInput>.makeStream(); feed = c; try await a.start(inputSequence: s)
        let turn = q.sync { generation }
        Task.detached(priority: .high) { do { for try await r in t.results { let e = CMTimeGetSeconds(r.range.end) * 1e3, fin = r.isFinal, now = Clock.ms(), s0 = CMTimeGetSeconds(r.range.start) * 1e3; var w: [(String, Double, Double)] = []; for u in r.text.runs { let g = u.audioTimeRange; w.append((String(r.text.characters[u.range]), g.map { CMTimeGetSeconds($0.start) * 1e3 } ?? (w.last?.2 ?? s0), g.map { CMTimeGetSeconds($0.end) * 1e3 } ?? (w.last?.2 ?? s0))) }; self.q.async { if turn == self.generation { self.text(w, fin, e, now) } } } } catch { print("recognizer: \(error)") } }
        try listen(file)
    }
    /// The default microphone, directly. (AVAudioEngine ties it to the current sound output in one device: with a broken or virtual output it does not start, after 10 s.)
    private func listen(_ file: URL?) throws {
        if Ears.failNext > 0 { Ears.failNext -= 1; throw NSError(domain: "a test: the device does not start", code: 1) }
        if let file { play(file); return }
        func check(_ e: OSStatus, _ what: String) throws { if e != noErr { throw NSError(domain: what, code: Int(e)) } }
        func at(_ s: AudioObjectPropertySelector, _ c: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress { .init(mSelector: s, mScope: c, mElement: kAudioObjectPropertyElementMain) }
        var a = at(kAudioHardwarePropertyDefaultInputDevice), d = AudioDeviceID(0), n = UInt32(MemoryLayout<AudioDeviceID>.size); try check(AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &a, 0, nil, &n, &d), "default microphone"); if d == 0 { throw NSError(domain: "no microphone", code: 1) }
        var f = AudioStreamBasicDescription(); n = UInt32(MemoryLayout<AudioStreamBasicDescription>.size); a = at(kAudioDevicePropertyStreamFormat, kAudioObjectPropertyScopeInput); try check(AudioObjectGetPropertyData(d, &a, 0, nil, &n, &f), "its format")
        var kind: UInt32 = 0; n = 4; a = at(kAudioDevicePropertyTransportType); AudioObjectGetPropertyData(d, &a, 0, nil, &n, &kind); builtIn = kind == kAudioDeviceTransportTypeBuiltIn
        var size: UInt32 = 256; a = at(kAudioDevicePropertyBufferFrameSize, kAudioObjectPropertyScopeInput); AudioObjectSetPropertyData(d, &a, 0, nil, 4, &size)                       // small pieces, soon
        guard f.mFormatFlags & kAudioFormatFlagIsFloat != 0, f.mBitsPerChannel == 32, let one = AVAudioFormat(standardFormatWithSampleRate: f.mSampleRate, channels: 1) else { throw NSError(domain: "a format it does not know", code: 1) }
        var p: AudioDeviceIOProcID?
        try check(AudioDeviceCreateIOProcIDWithBlock(&p, d, nil) { [weak self] _, list, _, _, _ in
            let now = Clock.ms(), b = list.pointee.mBuffers, c = max(1, Int(b.mNumberChannels)), k = Int(b.mDataByteSize) / 4 / c; guard let self, k > 0, let x = b.mData?.assumingMemoryBound(to: Float.self), let o = AVAudioPCMBuffer(pcmFormat: one, frameCapacity: AVAudioFrameCount(k)), let y = o.floatChannelData?[0] else { return }
            o.frameLength = AVAudioFrameCount(k); var any = false; for i in 0..<k { y[i] = x[i * c]; any = any || y[i] != 0 }; self.q.async { self.alive(any, Double(k) / f.mSampleRate); self.sound(o, now) }                                                             // (the first channel)
        }, "opening the microphone")
        let e = AudioDeviceStart(d, p); if e != noErr { AudioDeviceDestroyIOProcID(d, p!); try check(e, "starting the microphone") }; device = d; proc = p
        if !watching { watching = true; a = at(kAudioHardwarePropertyDefaultInputDevice); AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &a, DispatchQueue.global()) { [weak self] _, _ in self?.onDevice?() } }
    }
    /// Nothing but zeros from the very start: it is switched off (a closed lid does that) or not allowed. Once it has given any sound it counts as alive: many headsets send zeros while nobody speaks.
    private func alive(_ any: Bool, _ secs: Double) { if any { if !heardAny, dead >= 2 { onDead?(false) }; heardAny = true } else if !heardAny, builtIn { let was = dead; dead += secs; if was < 2, dead >= 2 { onDead?(true) } } }
    private var builtIn = false               // only of the Mac's own microphone is it certain
    private var dead = 0.0, heardAny = false; var onDead: ((Bool) -> Void)?
    private var device = AudioDeviceID(0), proc: AudioDeviceIOProcID?, watching = false
    var onDevice: (() -> Void)?                               // the user has chosen another microphone
    /// The microphone is let go (its light goes out); `start` begins afresh.
    func stop() {
        if let p = proc { AudioDeviceStop(device, p); AudioDeviceDestroyIOProcID(device, p); proc = nil }
        // Each analyzer starts its audio timestamps at zero, including after a language switch.
        q.sync {
            generation += 1
            feed?.finish(); feed = nil; analyzer = nil; conv = nil; format = nil
            talking = false; loud = 0; dead = 0; heardAny = false; floor = -60
            finals = []; early_ = []; cut = 0; covered = 0; heard = 0
            pushed = -1; pushedAt = 0; textAt = 0; lastSound = 0; soundAt = 0
        }
    }

    private func play(_ u: URL) {
        Thread.detachNewThread { Thread.current.qualityOfService = .userInteractive; guard let f = try? AVAudioFile(forReading: u) else { print("cannot read \(u.path)"); return }
            let n = AVAudioFrameCount(f.processingFormat.sampleRate / 100); let start = Clock.ms(); var k = 0.0; let quiet = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: n)!; quiet.frameLength = n
            while true { guard let b = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: n) else { return }; let more = f.framePosition < f.length && (try? f.read(into: b, frameCount: n)) != nil && b.frameLength > 0
                k += 1; let due = start + k * 10; while Clock.ms() < due { usleep(300) }; self.q.async { self.sound(more ? b : quiet, due) }; if !more && k * 10 > Double(f.length) / f.processingFormat.sampleRate * 1e3 + 2500 { return } } }
    }
    /// 10 ms or so of sound that ended at `now`
    private func sound(_ b: AVAudioPCMBuffer, _ now: Double) {
        guard let f = format else { return }
        if conv == nil { conv = AVAudioConverter(from: b.format, to: f); conv?.primeMethod = .none; t0 = now }
        let o = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: AVAudioFrameCount(Double(b.frameLength) * f.sampleRate / b.format.sampleRate) + 32)!; var given = false
        conv?.convert(to: o, error: nil) { _, s in if given { s.pointee = .noDataNow; return nil }; given = true; s.pointee = .haveData; return b }
        if !local { if o.frameLength > 0, let p = o.int16ChannelData?[0] { onPcm?(Data(bytes: p, count: Int(o.frameLength) * 2), now) }; return }
        if o.frameLength > 0 { feed?.yield(AnalyzerInput(buffer: o)); heard += Double(o.frameLength) / f.sampleRate * 1e3; onSound?(o, now) }
        // loudness against the room's own noise
        guard let p = b.floatChannelData?[0] else { return }; var e = 0.0; for i in 0..<Int(b.frameLength) { e += Double(p[i] * p[i]) }; let db = 10 * log10(e / Double(max(1, b.frameLength)) + 1e-10)
        floor = db < floor ? db * 0.3 + floor * 0.7 : min(floor + 0.02, -30); let is_ = db > max(floor + 12, -52); loud = is_ ? loud + 1 : 0
        if loud >= 3 { if !talking && trace { print(String(format: "%7.0f  sound", now - t0)) }; talking = true }
        if is_ && talking { lastSound = now; soundAt = heard }
        // Mandarin interim results can represent the entire utterance as one untimed run.
        // Keep pauses within a phrase and finalize each utterance before the next one.
        if talking, now - lastSound >= (mandarin ? max(early, 400) : early), pushed < soundAt {
            pushed = soundAt; pushedAt = now; push(1000)
            if mandarin, let analyzer { Task { try? await analyzer.finalize(through: nil) } }
        }
        check(now)
    }
    private func push(_ ms: Double) {
        guard let f = format, let o = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: AVAudioFrameCount(f.sampleRate * ms / 1e3)) else { return }; o.frameLength = o.frameCapacity
        let l = UnsafeMutableAudioBufferListPointer(o.mutableAudioBufferList); for b in l { memset(b.mData, 0, Int(b.mDataByteSize)) }; feed?.yield(AnalyzerInput(buffer: o)); heard += ms
    }
    private var soundAt = 0.0                                  // audio time of the last sound
    private func text(_ w: [(String, Double, Double)], _ fin: Bool, _ end: Double, _ now: Double) {
        if fin { finals += w; finals.removeAll { $0.2 <= cut }; early_ = [] } else { early_ = w }; covered = max(covered, end); textAt = now
        if trace { print(String(format: "%7.0f  %@ up to %.0f%@: %@", now - t0, fin ? "FINAL" : "early", end, pushedAt > 0 ? String(format: " (%.0f ms after the push)", now - pushedAt) : "", w.map { String(format: "%@[%.0f]", $0.0, $0.1) }.joined())) }
        onWords?(pending)
    }
    private var pending: String { (finals + early_).filter { $0.1 >= cut - 1 }.map { $0.0 }.joined().trimmingCharacters(in: CharacterSet(charactersIn: " .,。，、　\n")) }
    private func check(_ now: Double) {
        guard talking, now - lastSound >= (mandarin ? max(limit, 520) : limit), (covered >= soundAt && now - textAt >= 8) || now - lastSound > 1500 else { return }     // silent long enough, and the text has caught up (it comes in bursts)
        talking = false; let p = pending; cut = soundAt + 60; if !p.isEmpty { onSentence?(p, lastSound, now) }
    }
}
