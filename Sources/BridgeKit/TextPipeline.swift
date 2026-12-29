import Foundation

public struct LabelScore: Sendable {
    public let label: String
    public let probability: Double
}

public enum TextOutput: Sendable {
    case embedding(vector: [Float], similarity: Double?)
    case classification([LabelScore])
    case generation(text: String, tokens: Int, stop: String)

    public var text: String {
        switch self {
        case .embedding(let vector, _):
            return "[" + vector.map { String($0) }.joined(separator: ", ") + "]"
        case .classification(let scores):
            return scores.map { "\($0.label)\t\($0.probability)" }.joined(separator: "\n")
        case .generation(let text, _, _):
            return text
        }
    }
}

public struct RunReport: Sendable {
    public let output: TextOutput
    public let inputTokens: Int
    public let predictions: Int
    public let elapsedMilliseconds: Double
    public let plan: String
    public let policy: ComputePolicy
    public let fallback: String?
}

extension ModelDetails {
    func padded(_ ids: [Int32]) throws -> ([Int32], [Int32]) {
        guard !ids.isEmpty, ids.allSatisfy({ $0 >= 0 && $0 < vocabSize }) else {
            throw BridgeError("The tokenizer did not return valid IDs for this model.")
        }
        guard ids.count <= length else {
            throw BridgeError("Input needs \(ids.count) tokens. Shorten it or convert with a context longer than \(length) tokens.")
        }
        let padding = length - ids.count
        return (ids + Array(repeating: padID, count: padding),
                Array(repeating: 1, count: ids.count) + Array(repeating: 0, count: padding))
    }
}

func rankedScores(logits: [Float], labels: [String]) throws -> [LabelScore] {
    guard let peak = logits.max(), logits.count == labels.count, logits.allSatisfy(\.isFinite) else {
        throw BridgeError("The label list does not match the model scores.")
    }
    let weights = logits.map { exp(Double($0) - Double(peak)) }
    let total = weights.reduce(0, +)
    return zip(labels, weights).map { LabelScore(label: $0, probability: $1 / total) }
        .sorted { $0.probability > $1.probability }
}

func cosine(_ a: [Float], _ b: [Float]) throws -> Double {
    guard a.count == b.count else { throw BridgeError("Embedding dimensions differ.") }
    var dot = 0.0, aa = 0.0, bb = 0.0
    for (x, y) in zip(a, b) {
        dot += Double(x) * Double(y)
        aa += Double(x) * Double(x)
        bb += Double(y) * Double(y)
    }
    guard aa > 0 && bb > 0 else { throw BridgeError("Cannot compare a zero embedding.") }
    return min(1, max(-1, dot / sqrt(aa * bb)))
}

/// Core ML owns every forward pass. Only unsupported tokenizers need Python at inference.
public actor TextPipeline {
    private let engine = InferenceEngine()
    private struct NativeTokens {
        let data: Data
        let pieces: WordPiece?
        let words: WordLevel?
    }
    private var tokenizerCache: NativeTokens?

    public init() {}

    /// Avoid rebuilding a large vocabulary for every run. Comparing the actual
    /// file also handles a tokenizer being replaced at the same URL.
    private func tokenizer(for model: LocalModel) throws -> NativeTokens {
        let data = try Data(contentsOf: model.tokenizer)
        if let tokenizerCache, tokenizerCache.data == data { return tokenizerCache }
        let usePieces = ["bert", "distilbert"].contains(model.details.family)
        let native = NativeTokens(data: data, pieces: usePieces ? WordPiece(data: data) : nil,
                                  words: WordLevel(data: data))
        tokenizerCache = native
        return native
    }

    public func run(model: LocalModel, text: String, comparison: String = "", limit: Int = 32,
                    policy: ComputePolicy, worker: Worker, media: URL? = nil,
                    engine: String = "coreml", allowFallback: Bool = true,
                    onText: (@Sendable (String) async -> Void)? = nil,
                    progress: @escaping ProgressUpdate = { _ in }) async throws -> RunReport {
        try Task.checkCancellation()
        let details = model.details
        guard engine == "coreml" || engine == "source" || model.extraEngines.contains(engine) else {
            throw BridgeError("Unknown inference engine: \(engine).")
        }
        if engine == "source" || model.status == "hybrid" || ![.generation, .classification, .embedding].contains(details.task) {
            let result = try await worker.run(model: model, text: text, media: media, limit: limit,
                                              policy: policy, engine: engine, progress: progress)
            var elapsed = result.elapsedMilliseconds
            let output: TextOutput
            if engine == "source" && details.task == .embedding {
                guard let vector = result.vector, !vector.isEmpty, vector.allSatisfy(\.isFinite) else {
                    throw BridgeError("The source runtime returned an invalid embedding.")
                }
                var similarity: Double?
                if !comparison.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    let other = try await worker.run(model: model, text: comparison, media: nil, limit: limit,
                                                     policy: policy, engine: engine, progress: progress)
                    guard let values = other.vector, values.allSatisfy(\.isFinite) else {
                        throw BridgeError("The source runtime returned an invalid comparison embedding.")
                    }
                    similarity = try cosine(vector, values)
                    elapsed += other.elapsedMilliseconds
                }
                output = .embedding(vector: vector, similarity: similarity)
            } else if (engine == "source" && details.task == .classification)
                      || (details.task.requiresMedia && !model.labels.isEmpty && result.logits != nil) {
                guard let logits = result.logits else { throw BridgeError("The source runtime returned no classification scores.") }
                output = .classification(try rankedScores(logits: logits, labels: model.labels))
            } else {
                output = .generation(text: result.text, tokens: result.outputTokens, stop: "Completed")
            }
            return RunReport(output: output,
                             inputTokens: 0, predictions: 0, elapsedMilliseconds: elapsed,
                             plan: result.plan, policy: policy, fallback: nil)
        }
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw BridgeError("Enter some text first.")
        }
        await progress("Tokenizing locally")
        try Task.checkCancellation()
        let native = try tokenizer(for: model)
        func encode(_ value: String) async throws -> [Int32] {
            try Task.checkCancellation()
            if let ids = native.words?.encode(value) ?? native.pieces?.encode(value) { return ids }
            return try await worker.encode(value, model: model)
        }
        func decode(_ ids: [Int32]) async throws -> String {
            if let string = native.words?.decode(ids) { return string }
            return try await worker.decode(ids, model: model)
        }
        let package = try model.package(for: engine)
        let prompt = try await encode(text)
        var elapsed = 0.0, plan = "", count = 0, active = policy
        var fallback: String?
        var tokens = prompt.count

        func predict(_ ids: [Int32]) async throws -> [Float] {
            try Task.checkCancellation()
            let (input, mask) = try details.padded(ids)
            let output = details.task == .embedding ? "embedding" : "logits"
            let result: Prediction
            do {
                result = try await self.engine.predict(package: package, inputIDs: input,
                                                  attentionMask: mask, output: output, policy: active)
            } catch let error as ComputeFailure where allowFallback && active.permitsCPURetry {
                try Task.checkCancellation()
                await progress("Core ML couldn’t run that configuration. Trying CPU only.")
                fallback = "Used CPU only. \(error.localizedDescription)"
                active = .cpuOnly
                result = try await self.engine.predict(package: package, inputIDs: input,
                                                  attentionMask: mask, output: output, policy: active)
            }
            elapsed += result.elapsedMilliseconds
            plan = result.plan
            count += 1
            return result.values
        }

        await progress("Running Core ML")
        let output: TextOutput
        switch details.task {
        case .embedding:
            let vector = try await predict(prompt)
            var similarity: Double?
            if !comparison.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let other = try await encode(comparison)
                tokens += other.count
                similarity = try cosine(vector, await predict(other))
            }
            output = .embedding(vector: vector, similarity: similarity)
        case .classification:
            let logits = try await predict(prompt)
            output = .classification(try rankedScores(logits: logits, labels: model.labels))
        case .generation:
            guard limit > 0, prompt.count < details.length else {
                throw BridgeError("Leave room in the \(details.length)-token context for at least one new token.")
            }
            let steps = min(limit, details.length - prompt.count)
            var generated: [Int32] = []
            var completion = ""
            var reason = steps == limit ? "Token limit" : "Context full"
            var decoder: InferenceEngine.Decoder?
            if engine == "coreml-kv" { _ = try details.padded(prompt) }

            func cachedPrediction() async throws -> Prediction {
                if let decoder, let token = generated.last { return try await decoder.append(token) }
                let fresh = try await self.engine.beginGeneration(package: package, policy: active, context: details.length)
                let prefix = prompt + generated
                guard let last = prefix.last else { throw BridgeError("An initial token is required.") }
                for id in prefix.dropLast() {
                    let result = try await fresh.append(id)
                    elapsed += result.elapsedMilliseconds
                    count += 1
                }
                decoder = fresh
                return try await fresh.append(last)
            }
            for step in 1...steps {
                await progress("Generating token \(step) of \(steps)")
                let scores: [Float]
                if engine == "coreml-kv" {
                    let prediction: Prediction
                    do {
                        prediction = try await cachedPrediction()
                    } catch let error as ComputeFailure where allowFallback && active.permitsCPURetry {
                        try Task.checkCancellation()
                        // Reconstruct state from the exact prefix, without re-emitting it.
                        decoder = nil
                        active = .cpuOnly
                        fallback = "Rebuilt the KV cache on CPU. " + error.localizedDescription
                        await progress("Rebuilding the KV cache on CPU")
                        prediction = try await cachedPrediction()
                    }
                    scores = prediction.values
                    plan = prediction.plan
                    count += 1
                    elapsed += prediction.elapsedMilliseconds
                } else {
                    scores = try await predict(prompt + generated)
                }
                guard scores.count == details.vocabSize,
                      let index = scores.indices.max(by: { scores[$0] < scores[$1] }) else {
                    throw BridgeError("Decoder output does not match its vocabulary.")
                }
                let next = Int32(index)
                if model.eosIDs.contains(next) { reason = "End token"; break }
                generated.append(next)
                if let onText {
                    // Emit the complete decoded prefix: tokenizer boundaries can
                    // change earlier whitespace as additional tokens arrive.
                    completion = try await decode(generated)
                    if !completion.isEmpty { await onText(completion) }
                }
            }
            if onText == nil && !generated.isEmpty { completion = try await decode(generated) }
            output = .generation(text: completion, tokens: generated.count, stop: reason)
        default:
            throw BridgeError("This task requires the media inference runner.")
        }
        try Task.checkCancellation()
        return RunReport(output: output, inputTokens: tokens, predictions: count, elapsedMilliseconds: elapsed,
                         plan: plan, policy: active, fallback: fallback)
    }
}
