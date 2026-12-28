import Foundation

/// Native encoder for standard uncased BERT tokenizers. Unsupported configurations
/// return nil so the caller can use Hugging Face tokenizers instead.
public struct WordPiece: Sendable {
    private let vocabulary: [String: Int32]
    private let specials: [String: Int32]
    private let cls: Int32
    private let sep: Int32
    private let unknown: Int32
    private let longestPiece: Int

    public init?(url: URL) {
        guard url.isFileURL, let data = try? Data(contentsOf: url) else { return nil }
        self.init(data: data)
    }

    init?(data: Data) {
        guard let file = try? JSONDecoder().decode(TokenizerFile.self, from: data),
              file.version == "1.0", file.model.type == "WordPiece",
              file.model.unk_token == "[UNK]", file.model.continuing_subword_prefix == "##",
              file.model.max_input_chars_per_word == 100,
              file.normalizer.type == "BertNormalizer", file.normalizer.lowercase,
              file.normalizer.clean_text, file.normalizer.handle_chinese_chars,
              file.normalizer.strip_accents != false,
              file.pre_tokenizer == ["type": "BertPreTokenizer"] else { return nil }

        let vocab = file.model.vocab
        guard let cls = vocab["[CLS]"], let sep = vocab["[SEP]"], let unknown = vocab["[UNK]"],
              vocab.values.allSatisfy({ $0 >= 0 }), Set(vocab.values).count == vocab.count,
              file.post_processor.type == "TemplateProcessing",
              file.post_processor.single == [
                  ["SpecialToken": .init(id: "[CLS]", type_id: 0)],
                  ["Sequence": .init(id: "A", type_id: 0)],
                  ["SpecialToken": .init(id: "[SEP]", type_id: 0)]
              ], file.post_processor.special_tokens == [
                  "[CLS]": .init(id: "[CLS]", ids: [cls], tokens: ["[CLS]"]),
                  "[SEP]": .init(id: "[SEP]", ids: [sep], tokens: ["[SEP]"])
              ] else { return nil }

        var specials: [String: Int32] = [:]
        for token in file.added_tokens {
            guard ["[CLS]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"].contains(token.content),
                  token.special, !token.normalized, !token.single_word, !token.lstrip, !token.rstrip,
                  vocab[token.content] == token.id, specials[token.content] == nil else { return nil }
            specials[token.content] = token.id
        }
        self.vocabulary = vocab
        self.specials = specials
        self.cls = cls
        self.sep = sep
        self.unknown = unknown
        self.longestPiece = min(100, vocab.keys.lazy.map { $0.unicodeScalars.count }.max() ?? 100)
    }

    /// Includes CLS and SEP. Padding and truncation belong to the caller's model-length policy.
    public func encode(_ text: String) -> [Int32]? {
        var ids = [cls]
        // Match literal added tokens before case and accent normalization.
        var remaining = text.unicodeScalars[...]
        var plain = String.UnicodeScalarView()
        while let scalar = remaining.first {
            if scalar == "[", let special = specials.first(where: { remaining.starts(with: $0.key.unicodeScalars) }) {
                encodePlain(String(plain), into: &ids)
                plain.removeAll(keepingCapacity: true)
                ids.append(special.value)
                remaining = remaining.dropFirst(special.key.utf8.count)
            } else {
                guard Self.hasStableCategory(scalar) else { return nil }
                plain.append(scalar)
                remaining = remaining.dropFirst()
            }
        }
        encodePlain(String(plain), into: &ids)
        ids.append(sep)
        return ids
    }

    private func encodePlain(_ text: String, into ids: inout [Int32]) {
        var word: [Unicode.Scalar] = []
        for scalar in text.decomposedStringWithCanonicalMapping.unicodeScalars {
            switch scalar {
            case "\t", "\n", "\r": break
            case "\u{FFFD}": continue
            default:
                switch scalar.properties.generalCategory {
                case .control, .format, .privateUse, .nonspacingMark: continue
                default: break
                }
            }
            let space = scalar.properties.isWhitespace
            if space || Self.isIsolated(scalar) {
                appendWord(word, to: &ids)
                word.removeAll(keepingCapacity: true)
                if !space { ids.append(vocabulary[String(scalar)] ?? unknown) }
            } else if word.count <= 100 {
                // Scalar lowercase avoids contextual changes such as final Greek sigma.
                word.append(contentsOf: scalar.properties.lowercaseMapping.unicodeScalars)
            }
        }
        appendWord(word, to: &ids)
    }

    // Hugging Face tokenizers 0.22 uses older Unicode categories than macOS.
    // Defer newer punctuation, marks and known reclassifications to that implementation.
    private static func hasStableCategory(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0...127: return true
        case 0x166D, 0x1734, 0x1885, 0x1886, 0xA9BD, 0x111C9, 0x1171E: return false
        default: break
        }
        guard let age = scalar.properties.age else { return false }
        guard age.major > 8 else { return true }
        switch scalar.properties.generalCategory {
        case .format, .nonspacingMark: return false
        default: return !CharacterSet.punctuationCharacters.contains(scalar)
        }
    }

    private static func isIsolated(_ scalar: Unicode.Scalar) -> Bool {
        // BertPreTokenizer separates ASCII symbols and Unicode punctuation. These exact
        // CJK ranges reproduce BertNormalizer, including its historical extension gaps.
        switch scalar.value {
        case 33...47, 58...64, 91...96, 123...126,
             0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF,
             0x20000...0x2A6DF, 0x2A700...0x2B81F, 0x2B920...0x2CEAF, 0x2F800...0x2FA1F:
            return true
        default:
            return CharacterSet.punctuationCharacters.contains(scalar)
        }
    }

    private func appendWord(_ word: [Unicode.Scalar], to ids: inout [Int32]) {
        guard word.count <= 100 else { ids.append(unknown); return }
        let before = ids.count
        var start = 0
        while start < word.count {
            let prefix = start == 0 ? "" : "##"
            var end = min(word.count, start + longestPiece)
            while end > start {
                let piece = prefix + String(String.UnicodeScalarView(word[start..<end]))
                if let id = vocabulary[piece] {
                    ids.append(id)
                    break
                }
                end -= 1
            }
            guard end > start else {
                // A failed suffix makes the entire word unknown.
                ids.removeSubrange(before...)
                ids.append(unknown)
                return
            }
            start = end
        }
    }
}

// Mirror the tokenizer.json field names. Only the single-sequence template is supported.
private struct TokenizerFile: Decodable {
    let version: String
    let model: Model
    let normalizer: Normalizer
    let pre_tokenizer: [String: String]
    let post_processor: Template
    let added_tokens: [AddedToken]

    struct Model: Decodable {
        let type, unk_token, continuing_subword_prefix: String
        let max_input_chars_per_word: Int
        let vocab: [String: Int32]
    }
    struct Normalizer: Decodable {
        let type: String
        let clean_text, handle_chinese_chars, lowercase: Bool
        let strip_accents: Bool?
    }
    struct Template: Decodable {
        let type: String
        let single: [[String: Step]]
        let special_tokens: [String: Special]

        struct Step: Decodable, Equatable {
            let id: String
            let type_id: Int
        }
        struct Special: Decodable, Equatable {
            let id: String
            let ids: [Int32]
            let tokens: [String]
        }
    }
    struct AddedToken: Decodable {
        let id: Int32
        let content: String
        let special, single_word, lstrip, rstrip, normalized: Bool
    }
}
