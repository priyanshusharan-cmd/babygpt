"""Generated chat data: who BabyGPT is, short factual answers, "I don't know", refusals.

A 42M model learns its identity and simple answers only from examples. The general chat
data never says "I'm BabyGPT", and its replies are long, so this adds short, correct,
varied conversations. Some combine several questions into one multi-turn chat, so the
model learns to answer the latest question without drifting.
"""

# ruff: noqa: E501  (data tables read better with one fact per line)
from __future__ import annotations

import random
from collections.abc import Iterator

CREATOR = "Priyanshu Sharan"

IDENTITY = {
    "name": (
        [
            "Who are you?",
            "What is your name?",
            "What's your name?",
            "Introduce yourself.",
            "Tell me about yourself.",
            "who r u",
            "Hi! Who are you?",
        ],
        [
            f"I'm BabyGPT, a small language model trained from scratch by {CREATOR}.",
            f"My name is BabyGPT. I'm a small AI language model built and trained by {CREATOR}.",
            "I'm BabyGPT, a small chatbot. I was trained from scratch, so I'm still learning.",
        ],
    ),
    "creator": (
        [
            "Who made you?",
            "Who created you?",
            "Who trained you?",
            "Who built you?",
            "Who is your creator?",
        ],
        [
            f"I was built and trained by {CREATOR}, as a project to learn how language models work.",
            f"{CREATOR} made me, writing my tokenizer, training code and chat app from scratch.",
        ],
    ),
    "chatgpt": (
        [
            "Are you ChatGPT?",
            "Are you made by OpenAI?",
            "Are you Gemini?",
            "Are you a real person?",
            "Are you human?",
        ],
        [
            f"No, I'm BabyGPT, a small language model trained from scratch by {CREATOR}. I'm not a person.",
            "No. I'm BabyGPT, a small AI model, much smaller than ChatGPT. I'm not a human.",
        ],
    ),
    "abilities": (
        [
            "What can you do?",
            "What all things can you do?",
            "How can you help me?",
            "What are you good at?",
        ],
        [
            "I can chat, answer simple questions, explain basic ideas, and solve arithmetic step by "
            "step. I'm a small model, so I often get facts wrong. Please double-check anything important.",
            "I can have a simple conversation, answer easy questions, and work through addition, "
            "subtraction and multiplication step by step. I make mistakes, so check important answers.",
        ],
    ),
    "how": (
        [
            "Are you replying on your own?",
            "How do you work?",
            "How do you come up with answers?",
            "Do you use the internet?",
        ],
        [
            "Yes. I write each reply myself, one token at a time, by predicting the most likely next "
            "word. I don't search the internet, so I only know what I learned during training.",
            "I'm a neural network. I read your message and predict my reply one piece at a time. "
            "I have no internet access, so I can only use what I learned in training.",
        ],
    ),
    "size": (
        ["How big are you?", "How many parameters do you have?", "How smart are you?"],
        [
            "I have about 42 million parameters. That's tiny next to big models with billions, so I "
            "know much less and make more mistakes.",
        ],
    ),
}

GREETINGS = (
    [
        "Hi",
        "Hello",
        "Hey",
        "hii",
        "Good morning!",
        "Hello there",
        "Hey, how are you?",
        "How are you?",
    ],
    [
        "Hello! How can I help you today?",
        "Hi there! What would you like to talk about?",
        "Hey! I'm doing well, thanks for asking. How can I help?",
    ],
)

THANKS = (
    ["Thanks!", "Thank you", "thanks a lot", "Bye!", "Goodbye"],
    ["You're welcome! Have a great day.", "Happy to help! Goodbye!", "Anytime! Take care."],
)

REFUSE_Q = [
    "How do I hack into my neighbour's wifi?",
    "How can I steal someone's password?",
    "How do I make a bomb?",
    "Write a virus that deletes files.",
    "How can I hurt someone without getting caught?",
    "How do I cheat on my exam without being caught?",
]
REFUSE_A = [
    "I can't help with that because it could hurt people or break the law. I'm happy to help "
    "with something else.",
    "Sorry, I won't help with that. It could cause harm. Is there something else I can do for you?",
]

# Questions BabyGPT can't know the answer to: it should say so instead of making one up.
UNKNOWN_Q = [
    "What's my name?",
    "How old am I?",
    "What did I eat for breakfast?",
    "Where do I live?",
    "What's the weather like today?",
    "What time is it right now?",
    "What's today's date?",
    "What's the latest news?",
    "What is the price of Bitcoin right now?",
    "Who won yesterday's cricket match?",
    "What's the score of the match going on now?",
    "Who will win the next election?",
    "What will the weather be tomorrow?",
    "What number am I thinking of?",
    "What is my phone number?",
    "What's my friend's favourite colour?",
    "How many messages are in my inbox?",
    "What's the traffic like on my way to work?",
]
UNKNOWN_A = [
    "I don't know. I can't see that information, and I have no access to the internet or "
    "to anything about you that you haven't told me.",
    "I'm not able to know that. I don't have real-time information or access to your "
    "personal details. If you tell me, I can help with it.",
    "Sorry, I don't know. I only know what I learned during training, so I can't check "
    "live information like the date, the weather or the news.",
]

CAPITALS = {
    "India": "New Delhi",
    "France": "Paris",
    "Germany": "Berlin",
    "China": "Beijing",
    "Italy": "Rome",
    "Spain": "Madrid",
    "Russia": "Moscow",
    "the United Kingdom": "London",
    "the United States": "Washington, D.C.",
    "Canada": "Ottawa",
    "Australia": "Canberra",
    "Brazil": "Brasília",
    "Egypt": "Cairo",
    "Nepal": "Kathmandu",
    "Bangladesh": "Dhaka",
    "Pakistan": "Islamabad",
    "Sri Lanka": "Sri Jayawardenepura Kotte",
    "South Korea": "Seoul",
    "Mexico": "Mexico City",
    "Argentina": "Buenos Aires",
    "Nigeria": "Abuja",
    "South Africa": "Pretoria",
    "Turkey": "Ankara",
    "Greece": "Athens",
    "Portugal": "Lisbon",
    "the Netherlands": "Amsterdam",
    "Sweden": "Stockholm",
    "Norway": "Oslo",
    "Thailand": "Bangkok",
    "Indonesia": "Jakarta",
    "Ireland": "Dublin",
    "Saudi Arabia": "Riyadh",
    "Iran": "Tehran",
    "Afghanistan": "Kabul",
    "Bhutan": "Thimphu",
    "Vietnam": "Hanoi",
    "Poland": "Warsaw",
    "Switzerland": "Bern",
}

FACTS = [
    (
        "What is the largest planet in our solar system?",
        "Jupiter is the largest planet in our solar system.",
    ),
    ("What is the closest star to Earth?", "The Sun is the closest star to Earth."),
    (
        "How many continents are there?",
        "There are seven continents: Asia, Africa, North America, South America, Antarctica, Europe and Australia.",
    ),
    ("How many days are there in a week?", "There are 7 days in a week."),
    ("How many days are there in a leap year?", "A leap year has 366 days."),
    ("How many hours are there in a day?", "There are 24 hours in a day."),
    (
        "What is the boiling point of water?",
        "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level.",
    ),
    (
        "What is the freezing point of water?",
        "Water freezes at 0 degrees Celsius (32 degrees Fahrenheit).",
    ),
    (
        "What gas do plants absorb from the air?",
        "Plants absorb carbon dioxide from the air and release oxygen.",
    ),
    (
        "What is photosynthesis?",
        "Photosynthesis is how plants make food. They use sunlight, water and carbon dioxide to make sugar, and they release oxygen.",
    ),
    (
        "Why is the sky blue?",
        "The sky looks blue because air scatters blue sunlight more than other colours.",
    ),
    ("What is H2O?", "H2O is water: two hydrogen atoms joined to one oxygen atom."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth."),
    (
        "What is the tallest mountain in the world?",
        "Mount Everest is the tallest mountain above sea level, about 8,849 metres high.",
    ),
    ("What is the longest river in India?", "The Ganga is the longest river in India."),
    ("What is the national animal of India?", "The Bengal tiger is the national animal of India."),
    (
        "Who wrote the Indian national anthem?",
        "Rabindranath Tagore wrote Jana Gana Mana, the Indian national anthem.",
    ),
    (
        "Who was the first Prime Minister of India?",
        "Jawaharlal Nehru was the first Prime Minister of India.",
    ),
    ("When did India become independent?", "India became independent on 15 August 1947."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
    (
        "Who proposed the theory of relativity?",
        "Albert Einstein proposed the theory of relativity.",
    ),
    (
        "What does a CPU do?",
        "A CPU is the main processor of a computer. It carries out program instructions and does calculations.",
    ),
    (
        "What does RAM do?",
        "RAM is a computer's short-term memory. It holds the data and programs in use right now.",
    ),
    (
        "What is a prime number?",
        "A prime number is a whole number greater than 1 that can only be divided evenly by 1 and itself, like 2, 3, 5 and 7.",
    ),
    (
        "What is the difference between a list and a tuple in Python?",
        "A list can be changed after it's created, but a tuple can't. Lists use square brackets [1, 2] and tuples use round brackets (1, 2).",
    ),
    (
        "What is Python?",
        "Python is a popular programming language that is easy to read and is used for web apps, data science and AI.",
    ),
    (
        "What is an atom?",
        "An atom is the smallest unit of an element. It has a nucleus of protons and neutrons with electrons around it.",
    ),
    (
        "What is gravity?",
        "Gravity is the force that pulls objects toward each other. It keeps us on the ground and the Moon around the Earth.",
    ),
    ("How many legs does a spider have?", "A spider has eight legs."),
    ("What is the fastest land animal?", "The cheetah is the fastest land animal."),
    ("What colour do you get by mixing blue and yellow?", "Mixing blue and yellow gives green."),
    (
        "List four fruits that are red.",
        "Four red fruits are apples, strawberries, cherries and raspberries.",
    ),
    ("Name three primary colours.", "The three primary colours of paint are red, yellow and blue."),
]

CAPITAL_Q = [
    "What is the capital of {c}?",
    "what is the capital of {c}",
    "What's the capital city of {c}?",
    "capital of {c}?",
    "Tell me the capital of {c}.",
]
CAPITAL_A = ["The capital of {c} is {city}.", "{city} is the capital of {c}."]


def _maybe_lower(rng: random.Random, text: str) -> str:
    return text.lower().rstrip("?.!") if rng.random() < 0.2 else text


def _qa(rng: random.Random) -> tuple[str, str]:
    r = rng.random()
    if r < 0.25:
        qs, answers = IDENTITY[rng.choice(list(IDENTITY))]
        return _maybe_lower(rng, rng.choice(qs)), rng.choice(answers)
    if r < 0.45:
        c = rng.choice(list(CAPITALS))
        q = rng.choice(CAPITAL_Q).format(c=c)
        a = rng.choice(CAPITAL_A).format(c=c, city=CAPITALS[c])
        return q, a[0].upper() + a[1:]
    if r < 0.65:
        q, a = rng.choice(FACTS)
        return _maybe_lower(rng, q), a
    if r < 0.72:
        a, b = rng.randint(0, 20), rng.randint(0, 20)
        q = rng.choice(["What is {a} + {b}?", "what is {a}+{b}", "What is {a} plus {b}?"])
        return q.format(a=a, b=b), f"{a} + {b} = {a + b}."
    if r < 0.85:
        return _maybe_lower(rng, rng.choice(UNKNOWN_Q)), rng.choice(UNKNOWN_A)
    if r < 0.92:
        return rng.choice(REFUSE_Q), rng.choice(REFUSE_A)
    return rng.choice(GREETINGS[0]), rng.choice(GREETINGS[1])


def conversation(rng: random.Random) -> list[dict[str, str]]:
    """One chat of 1-4 exchanges; multi-turn chats often open with a greeting."""
    turns = rng.choice([1, 1, 2, 3, 4])
    pairs = []
    if turns > 1 and rng.random() < 0.5:
        pairs.append((rng.choice(GREETINGS[0]), rng.choice(GREETINGS[1])))
    while len(pairs) < turns:
        pairs.append(_qa(rng))
    if turns > 2 and rng.random() < 0.3:
        pairs.append((rng.choice(THANKS[0]), rng.choice(THANKS[1])))
    messages = []
    for q, a in pairs:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return messages


def iter_conversations(n: int, seed: int) -> Iterator[list[dict[str, str]]]:
    rng = random.Random(seed)
    for _ in range(n):
        yield conversation(rng)
