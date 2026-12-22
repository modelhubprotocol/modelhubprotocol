// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "mhp-coreml",
    platforms: [.macOS("26.0")],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.8"),
    ],
    targets: [
        .executableTarget(
            name: "mhp-coreml",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")]
        ),
        .testTarget(name: "mhp-coreml-tests", dependencies: ["mhp-coreml"]),
    ]
)
