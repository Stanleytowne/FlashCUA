import Foundation

/// The control process owns the worker's SSH stdin. Closing the pipe also works during warm-up.
@MainActor final class H200Worker {
    nonisolated static let bundled = Bundle.main.bundleIdentifier == "local.flashcua.h200"
    nonisolated static func usesPanel(_ args: [String]) -> Bool {
        args.contains { ["--panel", "--check", "--layout-check"].contains($0) }
    }
    // One explicit destination for the whole invocation. Never fail over screenshots.
    static let pro6000: Bool = {
        let args = CommandLine.arguments
        if args.contains("--h200") { return false }
        return args.contains("--pro6000") || Bundle.main.object(forInfoDictionaryKey: "FCBackend") as? String == "sm120"
    }()
    static var label: String { pro6000 ? "北京 · PRO 6000" : "H200 · GPU 6" }
    static var loadingDetail: String {
        pro6000 ? "正在连接北京实例并加载模型。等待期间不读取屏幕。" : "首次加载约 100 秒。等待期间不读取屏幕。"
    }
    struct Event: Decodable {
        let status: String
        var relay: String?
        var seconds: Double?
        var job: String?

        @MainActor var message: String {
            if H200Worker.pro6000 {
                switch status {
                case "busy": return "北京 PRO 6000 正在使用中，请稍后重试。"
                case "allocation": return "实例上的 GPU 已变化，请检查单卡配置。"
                case "connection": return "无法连接北京实例。请确认实例已开机，SSH 地址和端口未变。"
                default: break
                }
            }
            switch status {
            case "busy": return "GPU 6 正在使用中。请稍后重试。"
            case "allocation": return "节点分配或卡号已变化，已停止启动。"
            case "expired", "closed": return "本次服务已结束，点「重连」可重新加载。"
            case "failed": return "加载失败，检查节点日志 " + (job ?? "") + ".log"
            case "python": return "找不到本地 Python，请运行 h200/build_app.sh。"
            case "ready": return "已就绪"
            default: return "连接失败，请检查跳板机和 H200 节点的 SSH 配置。"
            }
        }
    }

    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private var stopped = false

    func start(size: String, notify: @escaping @MainActor (Event) -> Void) throws {
        guard let interpreter = Bundle.main.object(forInfoDictionaryKey: "FCPython") as? String,
              let script = Bundle.main.url(forResource: Self.pro6000 ? "pro_bridge" : "desktop", withExtension: "py") else {
            throw CocoaError(.fileNoSuchFile)
        }
        process.executableURL = URL(fileURLWithPath: interpreter)
        process.currentDirectoryURL = FileManager.default.homeDirectoryForCurrentUser
        process.arguments = ["-E", "-s", "-B", "-u", script.path, "--size", size]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        let source = output.fileHandleForReading
        DispatchQueue.global(qos: .userInitiated).async {
            var buffer = Data()
            while true {
                let data = source.availableData
                if data.isEmpty { break }
                buffer.append(data)
                while let end = buffer.firstIndex(of: 10) {
                    guard let event = try? JSONDecoder().decode(Event.self, from: buffer[..<end]) else {
                        DispatchQueue.main.async { notify(Event(status: "connection")) }
                        return
                    }
                    DispatchQueue.main.async { notify(event) }
                    if event.status != "ready" { return }
                    buffer.removeSubrange(...end)
                }
            }
            DispatchQueue.main.async { notify(Event(status: "connection")) }
        }
    }

    func stop() {
        if !stopped {
            stopped = true
            try? input.fileHandleForWriting.close()
        }
    }
}
