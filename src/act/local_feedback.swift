import Foundation

#if canImport(FoundationModels)
import FoundationModels

if #available(macOS 26.0, *) {
    guard SystemLanguageModel.default.isAvailable else {
        FileHandle.standardError.write(Data("The on-device language model is unavailable.\n".utf8))
        exit(1)
    }
    let input = FileHandle.standardInput.readDataToEndOfFile()
    guard let prompt = String(data: input, encoding: .utf8), !prompt.isEmpty else {
        exit(2)
    }
    let session = LanguageModelSession()
    do {
        let result = try await session.respond(to: prompt, options: GenerationOptions(temperature: 0.2))
        print(result.content)
        exit(0)
    } catch {
        FileHandle.standardError.write(Data("The on-device language model did not return feedback.\n".utf8))
        exit(1)
    }
}
#endif

FileHandle.standardError.write(Data("Apple Foundation Models requires a supported macOS installation.\n".utf8))
exit(1)
