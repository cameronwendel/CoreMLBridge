// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "CoreMLBridge",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "BridgeKit", targets: ["BridgeKit"]),
        .executable(name: "CoreMLBridge", targets: ["CoreMLBridge"]),
    ],
    targets: [
        .target(name: "BridgeKit"),
        .executableTarget(name: "CoreMLBridge", dependencies: ["BridgeKit"]),
        .testTarget(name: "BridgeKitTests", dependencies: ["BridgeKit"]),
        .testTarget(name: "AppTests", dependencies: ["CoreMLBridge", "BridgeKit"]),
    ]
)
