// swift-tools-version:5.9
import PackageDescription
import Foundation

// Opt in only for the private Unix-socket transport. Regular Live builds use the original network library.
let network: [LinkerSetting]
if let dir = ProcessInfo.processInfo.environment["FC_SSH_LIB_DIR"], dir.hasPrefix("/") {
    network = [.unsafeFlags([dir + "/libfcssh.a"]), .linkedLibrary("c++"), .linkedLibrary("z")]
} else {
    network = [.unsafeFlags(["-L../net/target/release"]), .linkedLibrary("livenet"), .linkedLibrary("z")]
}
let package = Package(name: "Live", platforms: [.macOS("26.0")], targets: [
    .target(name: "CLiveNet", linkerSettings: network),
    .executableTarget(name: "Live", dependencies: ["CLiveNet"], swiftSettings: [.unsafeFlags(["-Ounchecked"])]),
    .testTarget(name: "LiveTests", dependencies: ["Live"]),
])
