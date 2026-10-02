// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "LocalASRBenchmark",
    platforms: [.macOS("15.0")],
    dependencies: [
        .package(url: "https://github.com/soniqo/speech-swift.git", revision: "ca382eec35c3675be9670081612e19ad9496f4c7"),
        .package(url: "https://github.com/FluidInference/FluidAudio.git", revision: "0b1f46289fe27d95b5e66ad8be46e64f5ee02ae7", traits: [])
    ],
    targets: [
        .executableTarget(name: "LocalASRBenchmark", dependencies: [
            .product(name: "NemotronStreamingASR", package: "speech-swift"),
            .product(name: "AudioCommon", package: "speech-swift")
        ]),
        .executableTarget(name: "FluidASRBenchmark", dependencies: [
            .product(name: "FluidAudio", package: "FluidAudio")
        ])
    ],
    swiftLanguageModes: [.v5]
)
