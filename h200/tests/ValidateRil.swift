import Foundation

/// Use the same static checks as Session.tokens without constructing Hands or posting any events.
@main
struct ValidateRil {
    struct Run: Decodable {
        struct Row: Decodable { let text: String }
        let rows: [Row]
    }
    static func main() throws {
        for path in CommandLine.arguments.dropFirst() {
            let rows = try JSONDecoder().decode(Run.self, from: Data(contentsOf: URL(fileURLWithPath: path))).rows
            var errors = 0, clicks = 0
            for row in rows {
                var reader = RilReader()
                let events = reader.feed(("«" + row.text)[...])
                guard !events.isEmpty, events.allSatisfy({ Hands.problem($0) == nil }) else {
                    errors += 1
                    continue
                }
                if case .event("click", let args, _) = events[0], args.count == 2 { clicks += 1 }
            }
            print(path, "rows", rows.count, "invalid", errors, "clicks", clicks)
        }
    }
}
