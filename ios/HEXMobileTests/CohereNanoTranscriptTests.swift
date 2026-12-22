import CoreML
import XCTest
@testable import HEX

/// Cohere Transcribe 2 Nano's raw transcript text (issue #3716): a whole dictation the model
/// wrapped in quotation marks loses them, while quotes the person typed or partly quoted stay.
final class CohereNanoTranscriptTests: XCTestCase {
    func testAWrappedDictationLosesTheModelQuotes() {
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"Jutro rano jadę do Gdyni.\""), "Jutro rano jadę do Gdyni.")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\u{201C}Jutro rano jadę do Gdyni.\u{201D}"), "Jutro rano jadę do Gdyni.")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("  \"Jutro idę do sklepu\"  "), "Jutro idę do sklepu")
    }

    func testQuotesThePersonMeantStay() {
        // Half a pair, quotes only part of the way in, two pairs, nothing inside.
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"Jutro idę"), "\"Jutro idę")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("Powiedział \"jutro\" i wyszedł"), "Powiedział \"jutro\" i wyszedł")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"\u{201C}a\u{201D}\""), "\u{201C}a\u{201D}")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("\"\""), "\"\"")
        XCTAssertEqual(CohereNanoFrontend.unwrapped("Jutro idę do sklepu."), "Jutro idę do sklepu.")
    }

    func testAWrappedChunkKeepsItsNeighbourUnwrapped() {
        let chunks = ["\"Jutro rano jadę do Gdyni.\"", "Wrócę wieczorem."].map(CohereNanoFrontend.unwrapped)
        XCTAssertEqual(CohereNanoFrontend.joinTranscripts(chunks), "Jutro rano jadę do Gdyni. Wrócę wieczorem.")
    }

    // MARK: - Detected language (Automatic)

    /// The model's language tokens, written out from its vocabulary rather than read from the app.
    private static let languageTokens: [(code: String, id: Int)] = [
        ("ar", 28), ("de", 76), ("el", 77), ("en", 62), ("es", 169), ("fr", 69), ("it", 97),
        ("ja", 98), ("ko", 110), ("nl", 60), ("pl", 148), ("pt", 149), ("vi", 194), ("zh", 50),
    ]
    private static let decoderShape = [1, 1, 16384]

    /// Logits with every language token at `languages`, everything else at `others`, then `scores`
    /// written over them by token ID.
    private func logits(
        _ type: MLMultiArrayDataType = .float16,
        shape: [Int] = decoderShape,
        languages: Float = -20,
        others: Float = -30,
        _ scores: [Int: Float] = [:]
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
        for index in 0..<array.count { array[index] = NSNumber(value: others) }
        for token in Self.languageTokens where token.id < array.count { array[token.id] = NSNumber(value: languages) }
        for (id, score) in scores { array[id] = NSNumber(value: score) }
        return array
    }

    func testLanguageTokensMatchTheModelVocabulary() {
        XCTAssertEqual(
            CohereNanoSettings.languageTokenIDs,
            Dictionary(uniqueKeysWithValues: Self.languageTokens.map { ($0.code, Int32($0.id)) })
        )
        XCTAssertEqual(CohereNanoSettings.autoLanguageTokenID, 21)
    }

    func testEveryLanguageIsDetectedWhenItScoresHighest() throws {
        for type in [MLMultiArrayDataType.float16, .float32] {
            for shape in [Self.decoderShape, [200]] {
                for (code, id) in Self.languageTokens {
                    let array = try logits(type, shape: shape, [id: 7.5])
                    XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: array), code, "\(code) \(type.rawValue) \(shape)")
                }
            }
        }
    }

    func testSpacedOutLogitsAreReadByTheirStride() throws {
        // Every second value is a logit; the ones between would make German win.
        var values = [Float](repeating: -20, count: 400)
        values[69 * 2] = 9
        values[76] = 50
        try values.withUnsafeMutableBytes { buffer in
            let array = try MLMultiArray(
                dataPointer: XCTUnwrap(buffer.baseAddress), shape: [1, 1, 200], dataType: .float32, strides: [400, 400, 2]
            )
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: array), "fr")
        }
    }

    func testAHigherScoreOutsideTheLanguagesIsIgnored() throws {
        for type in [MLMultiArrayDataType.float16, .float32] {
            let array = try logits(type, [0: 90, 21: 95, 1000: 100, 16383: 99, 69: 4, 62: 3])
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: array), "fr")
        }
    }

    func testNegativeScoresStillPickTheHighest() throws {
        for type in [MLMultiArrayDataType.float16, .float32] {
            // Token 0 and the rest sit at 0, above every language.
            let array = try logits(type, others: 0, [97: -1.5, 76: -2])
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: array), "it")
        }
    }

    func testTiedLanguagesGoToTheAlphabeticallyFirst() throws {
        for type in [MLMultiArrayDataType.float16, .float32] {
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: try logits(type, [69: 5, 62: 5])), "en")
            // "zh" has the lower token ID, "vi" the earlier code.
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: try logits(type, [50: 5, 194: 5])), "vi")
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: try logits(type)), "ar")
        }
    }

    func testANonFiniteLanguageScoreDetectsNothing() throws {
        for type in [MLMultiArrayDataType.float16, .float32] {
            for bad in [Float.nan, .infinity, -.infinity] {
                for (code, id) in Self.languageTokens {
                    // Another language has a clear, finite win.
                    let winner = code == "fr" ? 62 : 69
                    let array = try logits(type, [winner: 9, id: bad])
                    XCTAssertNil(CohereNanoRuntime.bestLanguageCode(in: array), "\(code) \(bad) \(type.rawValue)")
                }
                let elsewhere = try logits(type, [0: bad, 21: bad, 1000: bad, 69: 9])
                XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: elsewhere), "fr", "\(bad) \(type.rawValue)")
            }
        }
    }

    func testTooFewLogitsDetectNothing() throws {
        for type in [MLMultiArrayDataType.float16, .float32] {
            // Vietnamese, token 194, is the last language token.
            XCTAssertNil(CohereNanoRuntime.bestLanguageCode(in: try logits(type, shape: [1], [:])))
            XCTAssertNil(CohereNanoRuntime.bestLanguageCode(in: try logits(type, shape: [194], [69: 9])))
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: try logits(type, shape: [195], [69: 9])), "fr")
            XCTAssertEqual(CohereNanoRuntime.bestLanguageCode(in: try logits(type, shape: [195], [194: 9])), "vi")
        }
    }

    func testUnsupportedLogitTypesDetectNothing() throws {
        for type in [MLMultiArrayDataType.int32, .double] {
            XCTAssertNil(CohereNanoRuntime.bestLanguageCode(in: try logits(type, [69: 9])), "\(type.rawValue)")
        }
    }

    func testChunksThatAgreeGiveTheirLanguage() {
        XCTAssertEqual(CohereNanoRuntime.agreedLanguage(["fr"]), "fr")
        XCTAssertEqual(CohereNanoRuntime.agreedLanguage(["fr", "fr", "fr"]), "fr")
    }

    func testChunksThatDisagreeOrDetectNothingGiveNoLanguage() {
        let cases: [[String?]] = [
            [], [nil], [nil, nil], ["fr", nil], [nil, "fr"], ["fr", nil, "fr"],
            ["fr", "en"], ["fr", "fr", "en"], ["en", "fr", "fr"], ["fr", "en", "fr"],
        ]
        for chunks in cases {
            XCTAssertNil(CohereNanoRuntime.agreedLanguage(chunks), "\(chunks)")
        }
    }

    func testDetectingTheDictationLanguageKeepsItsRegion() {
        for (code, dictation) in [("en", "en-US"), ("fr", "fr-CA"), ("zh", "zh-Hans-CN"), ("EN", "en_GB")] {
            // The other region is preferred, and must not replace the dictation's.
            for preferred in [[], ["en-AU", "fr-FR", "zh-Hant-TW"]] {
                XCTAssertNil(
                    CohereNanoSettings.resolvedDetectedLanguage(code: code, dictation: dictation, preferred: preferred),
                    "\(code) \(dictation) \(preferred)"
                )
            }
        }
    }

    func testAnotherDetectedLanguageTakesTheFirstPreferredRegion() {
        func resolved(_ code: String, _ preferred: [String]) -> String? {
            CohereNanoSettings.resolvedDetectedLanguage(code: code, dictation: "en-US", preferred: preferred)
        }
        XCTAssertEqual(resolved("fr", ["en-US", "fr-CA", "fr-FR"]), "fr-CA")
        XCTAssertEqual(resolved("fr", ["en-US", "fr-FR", "fr-CA"]), "fr-FR")
        XCTAssertEqual(resolved("FR", ["en-US", "fr-CA"]), "fr-CA")
        XCTAssertEqual(resolved("zh", ["en-US", "zh-Hant-TW"]), "zh-Hant-TW")
    }

    func testAnotherDetectedLanguageWithoutAPreferredRegionIsTheBareCode() {
        func resolved(_ code: String, _ preferred: [String]) -> String? {
            CohereNanoSettings.resolvedDetectedLanguage(code: code, dictation: "en-US", preferred: preferred)
        }
        XCTAssertEqual(resolved("fr", ["en-US", "de-DE"]), "fr")
        XCTAssertEqual(resolved("FR", []), "fr")
    }

    func testAnUnreadableDetectedCodeResolvesToNothing() {
        XCTAssertNil(CohereNanoSettings.resolvedDetectedLanguage(code: "", dictation: "en-US", preferred: ["en-US", "fr-FR"]))
    }

    func testDetectedFrenchIsSpacedForThePreferredRegion() {
        func spaced(preferred: [String]) -> String {
            let language = CohereNanoSettings.resolvedDetectedLanguage(code: "fr", dictation: "en-US", preferred: preferred)
            return FrenchSpacing.apply("Tu viens ?", language: language)
        }
        XCTAssertEqual(spaced(preferred: ["en-US", "fr-CA"]), "Tu viens?")
        XCTAssertEqual(spaced(preferred: ["en-US"]), "Tu viens\u{202F}?")
    }
}
