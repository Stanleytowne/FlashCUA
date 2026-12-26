import XCTest
import CoreGraphics
@testable import Live

final class PanelTests: XCTestCase {
    func testLiveIsDefaultForBothBackends() {
        for flags in [[], ["--small"], ["--pro6000"], ["--h200", "--small"]] {
            XCTAssertFalse(H200Worker.usesPanel(flags))
        }
        for flag in ["--panel", "--check", "--layout-check"] {
            XCTAssertTrue(H200Worker.usesPanel(["--small", flag]))
        }
    }

    func testPanelClearsClickInQuartzCoordinates() throws {
        let screen = CGRect(x: 0, y: 0, width: 1920, height: 1080)
        let visible = CGRect(x: 0, y: 64, width: 1920, height: 992)
        var panel = CGRect(x: 734, y: 900, width: 452, height: 148)
        func move(_ x: CGFloat, _ y: CGFloat) -> CGPoint? {
            H200Panel.clearTarget(CGPoint(x: x, y: y), panel: panel, screen: screen, visible: visible)
        }
        XCTAssertNil(move(60, 65))
        XCTAssertNil(move(960, 300))
        panel.origin = try XCTUnwrap(move(960, 65))
        XCTAssertTrue(visible.contains(panel))
        XCTAssertNil(move(960, 65))
        panel.origin = try XCTUnwrap(move(960, 920))
        XCTAssertNil(move(960, 920))
        XCTAssertEqual(panel.minY, 900)
    }

    // Keep send and pause in a single actor turn. No screen, network or
    // microphone operation is allowed to start during these checks.
    func testEscapeThenReturnWhilePaused() async {
        await MainActor.run {
            let model = Model()
            model.stop()
            XCTAssertEqual(model.state, .off)
            model.typed = "  Show me the file\n"
            model.send()
            XCTAssertEqual(model.pending, "Show me the file")
            XCTAssertEqual(model.typed, "")
            XCTAssertEqual(model.words, model.pending)
            XCTAssertEqual(model.state, .connecting)
            XCTAssertFalse(model.mic)
            XCTAssertFalse(model.listening)
            model.toggle()
            XCTAssertNil(model.pending)
            XCTAssertEqual(model.state, .off)
        }
    }

    func testEscapeCancelsPendingRequest() async {
        await MainActor.run {
            let model = Model()
            model.typed = "Open my file"
            model.send()
            model.stop()
            XCTAssertNil(model.pending)
            XCTAssertEqual(model.state, .connecting)
            model.typed = "Search instead"
            model.send()
            XCTAssertEqual(model.pending, "Search instead")
            model.toggle()
            model.stop()
            XCTAssertEqual(model.state, .off)
        }
    }

    func testEmptyInputStaysPaused() async {
        await MainActor.run {
            let model = Model()
            model.typed = " \t\n"
            model.send()
            XCTAssertNil(model.pending)
            XCTAssertEqual(model.state, .off)
            XCTAssertFalse(model.listening)
        }
    }

    func testLocalSpeechLanguage() {
        XCTAssertEqual(VoiceLanguage.resolve(nil, bundled: true), .mandarin)
        XCTAssertEqual(VoiceLanguage.resolve("en_US", bundled: true), .english)
        XCTAssertEqual(VoiceLanguage.resolve("zh_CN", bundled: true), .mandarin)
        XCTAssertEqual(VoiceLanguage.resolve("invalid", bundled: true), .mandarin)
        XCTAssertEqual(VoiceLanguage.resolve(nil, bundled: false), .english)
    }

    func testVoiceRequiresServerOrLocalRecognition() async {
        await MainActor.run {
            XCTAssertFalse(Model.allowsVoice(local: false, endpoint: ["asr": "0"]))
            XCTAssertTrue(Model.allowsVoice(local: true, endpoint: ["asr": "0"]))
            XCTAssertTrue(Model.allowsVoice(local: false, endpoint: ["asr": "1"]))
            XCTAssertTrue(Model.allowsVoice(local: false, endpoint: [:])) // old servers
        }
    }
}
