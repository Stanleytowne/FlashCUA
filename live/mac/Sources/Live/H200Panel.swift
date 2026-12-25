import AppKit
import SwiftUI

/// Standalone interface for the private GPU worker. It never starts a microphone.
@MainActor final class H200Panel: ObservableObject {
    static let shared = H200Panel()
    @Published var instruction = ""
    @Published var execute = false
    @Published private(set) var loading = true
    @Published private(set) var active = false
    @Published private(set) var relay: String?
    @Published private(set) var detail = H200Worker.loadingDetail
    @Published private(set) var status = "正在加载"
    @Published private(set) var elapsed = 0
    private var window: KeyPanel?
    private var originalOrigin: CGPoint?
    private var worker: H200Worker?
    private var eyes: Eyes?
    private var hands: Hands?
    private var session: Session?
    private var key: StopKey?
    private var generation = 0
    private var timer: Timer?
    private var checking = false
    private var size = "1280x736"
    private var lastUpdate = Date()
    private var checkingFailures = 0

    var ready: Bool { relay != nil && !loading }
    var canSend: Bool { ready && !active && !instruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    static func run(_ args: [String]) {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let model = shared
        model.checking = args.contains("--check")
        if args.contains("--small") { model.size = "1024x576" }
        Eyes.use(model.size)
        Session.every = 100
        if !model.checking {
            model.present()
            if let i = args.firstIndex(of: "--layout-check"), i + 1 < args.count {
                model.layoutCheck(args[i + 1])
                return
            }
            NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated {
                    if model.active { model.finish("显示器发生变化，已停止。") }
                    model.place()
                }
            }
        }
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { model.shutdown() }
        }
        model.boot()
        app.run()
    }

    func boot() {
        guard worker == nil else { return }
        let engine = H200Worker()
        worker = engine
        loading = true
        status = "正在加载"
        detail = H200Worker.loadingDetail
        elapsed = 0
        let started = Date()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.elapsed = Int(Date().timeIntervalSince(started))
                if self.active && Date().timeIntervalSince(self.lastUpdate) > 25 {
                    self.finish("服务未响应，已停止屏幕共享。")
                    if self.checking { self.conclude(false) }
                }
                if self.checking && self.elapsed > (H200Worker.pro6000 ? 900 : 300) { self.conclude(false) }
            }
        }
        do {
            try engine.start(size: size) { [weak self, weak engine] event in
                guard let self, let engine, self.worker === engine else { return }
                self.handle(event)
            }
        } catch { handle(.init(status: "python")) }
    }

    private func handle(_ event: H200Worker.Event) {
        loading = false
        if event.status == "ready", let url = event.relay, url.hasPrefix("unix:/tmp/fcu-") {
            relay = url
            status = "已就绪"
            detail = "可先试跑圆靶，无需录屏或辅助功能权限。"
            if checking {
                print("Private worker ready in \(event.seconds ?? 0) s")
                send(test: 0)
            }
            return
        }
        shutdown()
        status = "未连接"
        detail = event.message
        if checking { print(event.message); conclude(false) }
    }

    private func shutdown() {
        timer?.invalidate()
        timer = nil
        if active { finish("已停止") }
        worker?.stop()
        worker = nil
        relay = nil
    }

    func quit() {
        shutdown()
        NSApp.terminate(nil)
    }

    func focusInput() { if !active { window?.makeKey() } }

    /// Permission setup is local and available even when the worker is busy.
    func prepareAccess() {
        guard !active, !checking else { return }
        if permissions() {
            detail = execute ? "录屏、辅助功能和 Esc 停止键已就绪。未共享屏幕。" : "录屏权限已就绪。未共享屏幕。"
        }
    }

    private func permissions() -> Bool {
        guard CGPreflightScreenCaptureAccess() || CGRequestScreenCaptureAccess() else {
            detail = "请在「隐私与安全性 → 屏幕与系统录音」允许 FlashCUA，再重新打开应用。"
            return false
        }
        if execute {
            guard AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary) else {
                detail = "请在「隐私与安全性 → 辅助功能」允许 FlashCUA，重新打开后再执行。"
                return false
            }
            if key?.works != true { key = StopKey { [weak self] in self?.stop() } }
            guard key?.works == true else {
                if !CGPreflightListenEventAccess() { CGRequestListenEventAccess() }
                detail = "无法监听 Esc。请在「隐私与安全性 → 输入监控」授权并重开。"
                return false
            }
        }
        return true
    }

    func send(test: Int? = nil) {
        guard let relay, !active, ready else { return }
        let text = test.map { H200TestImage.prompts[$0] } ?? instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        let dry = test != nil || !execute
        if test == nil {
            guard !checking, permissions() else { return }
            if !dry { Hands.readLayout(watch: false) }
        }
        // A non-activating panel must yield keyboard focus to the application being operated.
        if let window, window.isKeyWindow {
            window.orderOut(nil)
            window.orderFrontRegardless()
        }
        generation += 1
        let epoch = generation
        active = true
        lastUpdate = Date()
        status = test != nil ? "正在试跑" : dry ? "正在预览" : "正在执行"
        detail = test != nil ? "仅发送合成圆靶，不读取屏幕。" : dry ? "正在分析主屏幕，不操作鼠标或键盘。" : "正在共享主屏幕，按 Esc 停止。"
        let camera = Eyes()
        eyes = camera
        let driver = Hands(area: { camera.area }, dry: dry)
        // Match upstream Live's cursor feedback and rendering options.
        driver.keepPointer = UserDefaults.standard.object(forKey: "keep_pointer") as? Bool ?? true
        driver.lead = UserDefaults.standard.object(forKey: "lead") as? Double ?? 0
        if driver.keepPointer { Eyes.agent = { driver.pointer } }
        // ScreenCaptureKit excludes our panel, but the window server still
        // delivers clicks to it. Clear the target before posting the mouse event.
        driver.beforePoint = { [weak self] point in
            DispatchQueue.main.sync {
                guard let self, self.generation == epoch, let panel = self.window,
                      let screen = NSScreen.screens.first,
                      let origin = Self.clearTarget(point, panel: panel.frame, screen: screen.frame,
                                                    visible: screen.visibleFrame) else { return }
                if self.originalOrigin == nil { self.originalOrigin = panel.frame.origin }
                panel.setFrameOrigin(origin)
            }
        }
        hands = driver
        if let test {
            guard let image = H200TestImage.make(test) else {
                finish("无法生成测试画面。")
                if checking { conclude(false) }
                return
            }
            camera.useTestImage(image)
        } else {
            camera.onBlind = { [weak self] in Task { @MainActor in
                if self?.generation == epoch { self?.finish("屏幕不可见，已停止。") }
            } }
        }
        Task { @MainActor in
            guard generation == epoch else { return }
            if test == nil {
                do { try await camera.start(window: nil) }
                catch {
                    if generation == epoch { finish("录屏启动失败。请确认权限并重开 FlashCUA。") }
                    return
                }
                guard generation == epoch else { camera.stop(); return }
                Overlay.shared.cover(camera.area)
                Overlay.shared.working(true)
                driver.show = { [weak self] name, points, text in
                    MainActor.assumeIsolated {
                        guard self?.generation == epoch else { return }
                        Overlay.shared.act(name, points, text)
                    }
                }
            }
            guard let conn = Session(relay: relay, eyes: camera, hands: driver) else {
                finish("无法连接本地转发器，请重开应用。")
                if checking { conclude(false) }
                return
            }
            session = conn
            conn.onClosed = { [weak self] in Task { @MainActor in
                guard let self, self.generation == epoch else { return }
                self.finish("连接中断，已停止。")
                if self.checking { self.conclude(false) }
            } }
            conn.onStuck = { [weak self] in Task { @MainActor in
                if self?.generation == epoch { self?.finish("操作未产生变化，已停止。") }
            } }
            conn.onAction = { [weak self] _, reply, final in Task { @MainActor in
                guard let self, self.generation == epoch else { return }
                self.lastUpdate = Date()
                if final { self.respond(reply, dry: dry, test: test) }
            } }
            conn.start()
            conn.ctrl(["after_action": true])
            conn.say(text)
        }
    }

    // Quartz measures y from the main display's top, AppKit from its bottom.
    nonisolated static func clearTarget(_ point: CGPoint, panel: CGRect, screen: CGRect,
                                        visible: CGRect) -> CGPoint? {
        let target = CGPoint(x: point.x, y: screen.maxY - point.y)
        guard panel.insetBy(dx: -6, dy: -6).contains(target) else { return nil }
        let y = target.y > visible.midY ? visible.minY + 8 : visible.maxY - panel.height - 8
        return CGPoint(x: panel.minX, y: y)
    }

    private func respond(_ reply: String, dry: Bool, test: Int?) {
        if let index = test {
            let error = H200TestImage.error(reply, index)
            let ok = error.map { $0 <= 32 } ?? false
            if !ok { checkingFailures += 1 }
            let measured = error.map { String(format: "落点误差 %.1f 像素", $0) } ?? "未返回点击"
            let message = (ok ? "圆靶命中，" : "未命中，") + measured + "。未操作桌面。"
            finish(message)
            if checking {
                print("Synthetic frame \(index + 1) · \(reply) · \(message)")
                if index + 1 == H200TestImage.centers.count {
                    conclude(checkingFailures == 0)
                } else {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1) { self.send(test: index + 1) }
                }
            }
        } else if let end = Model.ending(reply) {
            finish(end.0)
        } else if dry {
            finish("建议动作  " + reply)
        } else {
            detail = "按 Esc 停止   " + reply
        }
    }

    func stop() {
        if active { finish("已停止操作和屏幕共享。") }
    }

    private func finish(_ message: String) {
        generation += 1
        hands?.retire()
        eyes?.stop()
        Eyes.agent = nil
        let old = session
        session = nil
        eyes = nil
        hands = nil
        old?.close(inBackground: true)
        if let originalOrigin {
            window?.setFrameOrigin(originalOrigin)
            self.originalOrigin = nil
        }
        if !checking { Overlay.shared.working(false) }
        active = false
        status = "已就绪"
        detail = message
    }

    private func conclude(_ success: Bool) {
        shutdown()
        print(success ? "Two isolated preview sessions passed." : "Desktop check failed.")
        exit(success ? 0 : 1)
    }
}

private extension H200Panel {
    func present() {
        let panel = KeyPanel(contentRect: CGRect(x: 0, y: 0, width: 452, height: 148),
                             styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        panel.contentView = NSHostingView(rootView: H200View(model: self))
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .canJoinAllApplications]
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isReleasedWhenClosed = false
        window = panel
        place()
        if !CommandLine.arguments.contains("--layout-check") { panel.orderFrontRegardless() }
    }

    func place() {
        guard let panel = window, let area = NSScreen.screens.first?.visibleFrame else { return }
        panel.setFrameTopLeftPoint(CGPoint(x: area.midX - panel.frame.width / 2, y: area.maxY - 8))
    }

    /// Render just our own view without displaying it or reading any screen contents.
    func layoutCheck(_ folder: String) {
        guard let view = window?.contentView else { exit(1) }
        for name in ["startup", "preview", "execute", "failed"] {
            switch name {
            case "preview":
                loading = false; relay = "offline"; status = "已就绪"
                detail = "可先试跑圆靶，无需录屏或辅助功能权限。"
            case "execute":
                execute = true; instruction = "在当前文稿里输入 Hello FlashCUA"
                detail = "请在「隐私与安全性 → 辅助功能」允许 FlashCUA，重新打开后再执行。"
            case "failed":
                relay = nil; status = "未连接"; detail = H200Worker.Event(status: "busy").message
            default: break
            }
            RunLoop.main.run(until: Date().addingTimeInterval(0.15))
            view.layoutSubtreeIfNeeded()
            guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(1) }
            view.cacheDisplay(in: view.bounds, to: bitmap)
            let path = URL(fileURLWithPath: folder).appendingPathComponent(name + ".png")
            guard let data = bitmap.representation(using: .png, properties: [:]) else { exit(1) }
            do { try data.write(to: path) } catch { exit(1) }
        }
    }
}

private struct H200View: View {
    @ObservedObject var model: H200Panel
    @FocusState private var editing: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 7) {
                Image(systemName: "cursorarrow.motionlines").foregroundStyle(.mint)
                Text("FlashCUA").font(.system(size: 14, weight: .semibold))
                Text(H200Worker.label).font(.system(size: 11, design: .monospaced)).foregroundStyle(.secondary)
                Button("权限") { model.prepareAccess() }
                    .buttonStyle(.plain).font(.system(size: 12)).foregroundStyle(.mint)
                    .disabled(model.active).help("按当前模式检查本机权限，不会开始共享")
                Spacer()
                if model.loading {
                    ProgressView().controlSize(.small)
                } else {
                    Circle().fill(model.active ? Color.orange : model.ready ? .mint : .secondary)
                        .frame(width: 7, height: 7)
                }
                Text(model.status + (model.loading ? "  \(model.elapsed) s" : ""))
                    .font(.system(size: 12)).monospacedDigit()
                Button { model.quit() } label: {
                    Image(systemName: "xmark.circle.fill").font(.system(size: 17)).foregroundStyle(.secondary)
                }.buttonStyle(.plain).help("退出 FlashCUA 并停止模型进程。云实例需另行关机。")
            }
            HStack(spacing: 9) {
                TextField("输入要在主屏幕上完成的任务", text: $model.instruction)
                    .font(.system(size: 14)).textFieldStyle(.plain).focused($editing)
                    .onTapGesture { model.focusInput(); editing = true }
                    .onSubmit { if model.canSend { editing = false; model.send() } }
                    .disabled(model.active).padding(.horizontal, 10).frame(height: 32)
                    .background(.white.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(editing ? Color.mint : .clear))
                if model.active {
                    Button("停止") { model.stop() }.tint(.red)
                } else if !model.ready && !model.loading {
                    Button("重连") { model.boot() }.tint(.blue)
                } else {
                    Button(model.execute ? "执行" : "预览") { editing = false; model.send() }
                        .tint(model.execute ? .orange : .blue).disabled(!model.canSend)
                }
            }.buttonStyle(.borderedProminent).controlSize(.large)
            HStack(spacing: 8) {
                Toggle("允许控制", isOn: $model.execute).toggleStyle(.switch)
                    .controlSize(.mini).tint(.orange).disabled(model.active)
                Text(model.execute ? "回车后共享主屏并操作键鼠" : "回车后共享主屏，不操作")
                    .foregroundStyle(model.execute ? Color.orange : .secondary)
                Spacer()
                Button { editing = false; model.send(test: 0) } label: {
                    Label("试跑圆靶", systemImage: "scope")
                }.buttonStyle(.plain).foregroundStyle(.mint)
                    .disabled(!model.ready || model.active).help("只发送合成图片，不会录屏或点击")
            }.font(.system(size: 12))
            Text(model.detail).font(.system(size: 12)).lineLimit(2)
                .frame(maxWidth: .infinity, minHeight: 30, alignment: .topLeading)
                .foregroundStyle(.white.opacity(0.8)).help(model.detail)
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .frame(width: 452, height: 148)
        .foregroundStyle(.white)
        .background(Color(red: 0.10, green: 0.115, blue: 0.14).opacity(0.98),
                    in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(.white.opacity(0.17)))
        .environment(\.colorScheme, .dark)
    }
}
