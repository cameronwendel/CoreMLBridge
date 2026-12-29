import Foundation

/// A narrow fast path for unmodified WordLevel tokenizers. Delegate complex
/// boundaries, unknown words, templates and special tokens to the HF worker.
struct WordLevel: Sendable {
    private let vocabulary: [String: Int32]
    private let tokens: [Int32: String]

    init?(data: Data) {
        guard data.count <= 8_000_000,
              data.range(of: Data("WordLevel".utf8)) != nil,
              let file = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              file["version"] as? String == "1.0",
              let added = file["added_tokens"] as? [Any], added.isEmpty,
              file["normalizer"] is NSNull, file["post_processor"] is NSNull, file["decoder"] is NSNull,
              file["pre_tokenizer"] as? [String: String] == ["type": "Whitespace"],
              let model = file["model"] as? [String: Any], model["type"] as? String == "WordLevel",
              let vocab = model["vocab"] as? [String: Int32], !vocab.isEmpty,
              vocab.values.allSatisfy({ $0 >= 0 }), Set(vocab.values).count == vocab.count else { return nil }
        vocabulary = vocab
        tokens = Dictionary(uniqueKeysWithValues: vocab.map { ($1, $0) })
    }

    func encode(_ text: String) -> [Int32]? {
        guard text.utf8.allSatisfy({ b in
            (65...90).contains(b) || (97...122).contains(b) || (48...57).contains(b)
                || b == 95 || b == 32 || (9...13).contains(b)
        }) else { return nil }
        let words = text.split(whereSeparator: \.isWhitespace)
        let ids = words.compactMap { vocabulary[String($0)] }
        return ids.count == words.count && !ids.isEmpty ? ids : nil
    }

    func decode(_ ids: [Int32]) -> String? {
        let words = ids.compactMap { tokens[$0] }
        return words.count == ids.count ? words.joined(separator: " ") : nil
    }
}
