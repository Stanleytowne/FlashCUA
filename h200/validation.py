"""Fresh questions and long, non-repeating source context for post-tuning validation.
Only repository sources are used as context. No answer tokens or target coordinates.
"""

from pathlib import Path
from workloads import chat

GENERAL = (
    ("zh", "设计一堂四十五分钟的天文课，让孩子用一盏灯和两个球理解月相。写出完整教案。"),
    ("en", "Write a detailed field guide for recognizing five common coastal landforms during a walk."),
    (
        "code",
        "Implement a CSV reader with support for escaped double quotes and embedded newlines in Go. Provide tests.",
    ),
    ("zh", "请介绍一个城市植物园如何规划夏季夜游路线，兼顾参观体验和动物休息。"),
    (
        "en",
        "Two old friends meet for the first time in twenty years in a used bookstore. Write the scene.",
    ),
    (
        "code",
        "Implement a bounded cache with time-based eviction in Python, including a deterministic fake clock test.",
    ),
    ("zh", "在一封给合作者的长信里讲清楚，怎样把十几个人组织起来做一次独立电影节。"),
    (
        "en",
        "Explain the circulation of ocean water to an interested reader using three different everyday analogies.",
    ),
    (
        "code",
        "Produce a complete HTML and CSS example of a responsive three-column magazine with a print stylesheet.",
    ),
    ("zh", "给工程团队做一份技术分享，详细讲解编译器中控制流图的构建及一个优化的例子。"),
    (
        "en",
        "Draft a nonfiction chapter on the history of street lighting and how it shaped daily life.",
    ),
    (
        "code",
        "Write a C++17 streaming moving average class that handles missing samples. Include an example and tests.",
    ),
    ("zh", "写一段悬疑故事，一个游客在同一天收到了来自三个不同时区的明信片。"),
    (
        "en",
        "Give a seminar on the difference between reliability and validity in survey research. Include examples.",
    ),
    (
        "code",
        "Write a TypeScript parser for a small arithmetic language with an AST, unary minus and operator precedence.",
    ),
    ("zh", "比较木刻和石版画的工艺流程，向第一次进入版画工作室的同学介绍两种技法。"),
    (
        "en",
        "Plan a hands-on workshop about measuring the speed of sound, including a section on sources of error.",
    ),
    (
        "code",
        "Implement a tree traversal iterator in Rust with examples of preorder and postorder traversal.",
    ),
)

QUESTIONS = (
    ("zh", "请用中文逐步分析所给代码中数据的流动，以及遇到错误时的处理过程。"),
    ("en", "Review the code for a new maintainer, including data layout, invariants and edge cases."),
    (
        "code",
        "Write a self-contained Python unittest suite for frame construction, header parsing and round trips.",
    ),
    ("zh", "写一份中文设计评审，给出这段代码中与延迟相关的具体行为和测试方法。"),
    (
        "en",
        "Explain what happens as several frames arrive in order, and how you could measure delays without synchronized clocks.",
    ),
    (
        "code",
        "Create a Python script that generates random examples using the token and action message formats shown above.",
    ),
)


def cases(tokenizer):
    for i, (lang, q) in enumerate(GENERAL):
        yield f"fresh_{lang}_{i:02d}", chat(q), 384
    base = Path(__file__).resolve().parents[1] / "live"
    docs = "\n\n".join(
        f"# {name}\n" + (base / name).read_text() for name in ("wire.py", "server.py", "session.py")
    )
    ids = tokenizer.encode(docs, add_special_tokens=False)
    assert len(ids) > 12288
    for size in (1024, 4096, 8192, 12288):
        context = tokenizer.decode(ids[:size])
        for i, (lang, q) in enumerate(QUESTIONS):
            yield f"ctx{size}_{lang}_{i}", chat("Python source excerpt\n" + context + "\n\n" + q), 384
