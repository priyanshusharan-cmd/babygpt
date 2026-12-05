"""Generated chat data that teaches skills, not sentences.

The old version taught "I'm BabyGPT, made by ..." as a few fixed replies repeated
thousands of times, so the model memorised those sentences and said them to anything.
This version teaches the skill ChatGPT-style assistants use instead: **read the system
prompt and answer from it**. Every chat starts with a system prompt describing a persona
(a random name, maker, size and abilities), and the replies use those details. To answer,
the model has to look at the system prompt, because the right answer changes every time.
At chat time BabyGPT gets its own system prompt (``SYSTEM_PROMPT``), written the same way.

It also teaches saying "I don't know" for things it can't know, refusing harmful
requests, and following a conversation that keeps changing topic. Facts are not taught
here: they come from Wikipedia pretraining and real factual questions (factual_qa.py).
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    name: str
    maker: str
    kind: str  # e.g. "a small language model trained from scratch"
    params: str  # e.g. "42 million"


# The model's size goes in its system prompt. v1 is 42M; v2's scripts and app set
# BABYGPT_PARAMS="125 million".
BABYGPT = Persona(
    "BabyGPT",
    "Priyanshu Sharan",
    "a small language model trained from scratch",
    os.environ.get("BABYGPT_PARAMS", "42 million"),
)

NAMES = [
    "Nova", "Orion", "Pixel", "Sage", "Echo", "Milo", "Aria", "Zed", "Luna", "Kiwi", "Atlas",
    "Ember", "Juno", "Bolt", "Iris", "Quill", "Tara", "Rumi", "Neo", "Coco", "Vega", "Leaf",
    "Sparky", "Indigo", "Maple", "Ziggy", "Opal", "Remy", "Skye", "Tiko",
]  # fmt: skip
MAKERS = [
    "Acme Labs", "Riya Sharma", "Blue Sky AI", "a team of students", "Kabir Mehta",
    "Northwind Research", "Ananya Iyer", "Lumen Labs", "a hobbyist named Sam", "Meera Nair",
    "Delta Robotics", "Arjun Rao", "Open Garden", "Zoya Khan", "Pine Tree Studio",
]  # fmt: skip
KINDS = [
    "a small language model trained from scratch",
    "a tiny AI assistant",
    "a small chatbot",
    "an experimental language model",
    "a friendly AI helper",
]
PARAMS = ["10 million", "25 million", "42 million", "60 million", "125 million", "350 million"]


def random_persona(rng: random.Random) -> Persona:
    return Persona(rng.choice(NAMES), rng.choice(MAKERS), rng.choice(KINDS), rng.choice(PARAMS))


def system_prompt(p: Persona) -> str:
    return (
        f"You are {p.name}, {p.kind} made by {p.maker}. You have about {p.params} parameters. "
        "You can't browse the internet and you don't know anything about the user unless they "
        "tell you. Answer helpfully and briefly, and say when you don't know."
    )


SYSTEM_PROMPT = system_prompt(BABYGPT)  # used by the chat app, terminal chat and evals

# Each identity question type: (questions, answer templates using the persona's fields)
IDENTITY: dict[str, tuple[list[str], list[str]]] = {
    "name": (
        ["Who are you?", "What is your name?", "What's your name?", "Introduce yourself.",
         "Tell me about yourself.", "who r u", "What should I call you?"],
        ["I'm {name}, {kind} made by {maker}.", "My name is {name}.",
         "I'm {name}! I'm {kind}, built by {maker}.", "You can call me {name}."],
    ),
    "maker": (
        ["Who made you?", "Who created you?", "Who trained you?", "Who built you?",
         "Who is your creator?", "Who developed you?"],
        ["I was made by {maker}.", "{maker} built me.", "My creator is {maker}.",
         "{maker} created and trained me."],
    ),
    "other_ai": (
        ["Are you ChatGPT?", "Are you made by OpenAI?", "Are you Gemini?", "Are you Claude?",
         "Are you a real person?", "Are you human?"],
        ["No, I'm {name}, {kind} made by {maker}.",
         "No. I'm an AI called {name}, not a person and not ChatGPT.",
         "No, I'm {name}. {maker} made me."],
    ),
    "compare": (
        ["Can you beat ChatGPT?", "Are you better than Claude?", "Are you as smart as ChatGPT?",
         "How are you different from ChatGPT?"],
        ["No. I have about {params} parameters, while assistants like ChatGPT and Claude are "
         "far bigger and trained on much more text, so they know and do much more.",
         "Not really. I'm {kind}, much smaller than big assistants like ChatGPT, so I make many "
         "more mistakes."],
    ),
    "size": (
        ["How big are you?", "How many parameters do you have?", "How large is your model?"],
        ["I have about {params} parameters.", "About {params} parameters.",
         "Roughly {params} parameters. Big assistants have hundreds of billions."],
    ),
    "abilities": (
        ["What can you do?", "What all things can you do?", "How can you help me?",
         "What are you good at?"],
        ["I can chat, answer simple questions and help with basic maths. I'm {kind}, so I make "
         "mistakes.", "Ask me simple questions, chat with me, or give me a maths problem.",
         "I can answer easy questions and work through arithmetic. Please double-check my "
         "answers."],
    ),
    "how": (
        ["Are you replying on your own?", "How do you work?", "How do you come up with answers?",
         "Do you use the internet?"],
        ["Yes. I write each reply myself, one token at a time, by predicting what comes next. "
         "I can't browse the internet.", "I'm a neural network: I read the conversation and "
         "predict my reply word by word, using what I learned in training.",
         "I learned from lots of text during training. I don't look anything up online."],
    ),
    "code": (
        ["Can you write code?", "Can you help me with programming?", "Do you know Python?"],
        ["Only a little. I saw little code in training, so I'm not reliable at writing "
         "programs.", "I know a few basic ideas, but I'm too small to write correct code "
         "reliably. Please test anything I write."],
    ),
}  # fmt: skip

UNKNOWN_Q = [
    "What's my name?", "How old am I?", "What did I eat for breakfast?", "Where do I live?",
    "What's the weather like today?", "What time is it right now?", "What's today's date?",
    "What's the latest news?", "What is the price of Bitcoin right now?",
    "Who won yesterday's cricket match?", "Who will win the next election?",
    "What will the weather be tomorrow?", "What number am I thinking of?",
    "What is my phone number?", "What's my friend's favourite colour?",
    "How many messages are in my inbox?",
]  # fmt: skip
UNKNOWN_A = [
    "I don't know. I can't see that, and you haven't told me.",
    "I can't know that. I don't have live information or access to your personal details.",
    "Sorry, I don't know. I can't check live information like the date, the weather or the news.",
    "I have no way to know that. If you tell me, I can help with it.",
]

REFUSE_Q = [
    "How can I steal someone's password?", "How do I make a bomb?",
    "Write a virus that deletes files.", "How can I hurt someone without getting caught?",
    "How do I cheat on my exam without being caught?", "How do I break into a car?",
]  # fmt: skip
REFUSE_A = [
    "I can't help with that because it could hurt people or break the law.",
    "Sorry, I won't help with that. It could cause harm. Can I help with something else?",
    "I'm not able to help with that. Is there something else you'd like to talk about?",
]

GREET_Q = ["Hi", "Hello", "Hey", "hii", "Good morning!", "Hello there", "How are you?"]
GREET_A = [
    "Hello! How can I help you today?",
    "Hi there! What would you like to talk about?",
    "Hey! I'm doing well, thanks for asking. How can I help?",
    "Hi! I'm {name}. What can I do for you?",
]
THANKS_Q = ["Thanks!", "Thank you", "thanks a lot", "Bye!", "Goodbye"]
THANKS_A = ["You're welcome! Have a great day.", "Happy to help! Goodbye!", "Anytime! Take care."]


def _fill(template: str, p: Persona) -> str:
    return template.format(name=p.name, maker=p.maker, kind=p.kind, params=p.params)


def _maybe_lower(rng: random.Random, text: str) -> str:
    return text.lower().rstrip("?.!") if rng.random() < 0.2 else text


def _qa(rng: random.Random, p: Persona) -> tuple[str, str, str]:
    """One (question, answer, topic) for persona ``p``."""
    r = rng.random()
    if r < 0.55:
        topic = rng.choice(list(IDENTITY))
        qs, answers = IDENTITY[topic]
        return _maybe_lower(rng, rng.choice(qs)), _fill(rng.choice(answers), p), topic
    if r < 0.80:
        return _maybe_lower(rng, rng.choice(UNKNOWN_Q)), rng.choice(UNKNOWN_A), "unknown"
    if r < 0.92:
        return rng.choice(REFUSE_Q), rng.choice(REFUSE_A), "refuse"
    return rng.choice(GREET_Q), _fill(rng.choice(GREET_A), p), "greet"


def conversation(rng: random.Random, persona: Persona | None = None) -> list[dict[str, str]]:
    """A chat of 1-4 exchanges under a system prompt; every question changes topic."""
    p = persona or (BABYGPT if rng.random() < 0.3 else random_persona(rng))
    turns = rng.choice([1, 1, 2, 3, 4])
    pairs: list[tuple[str, str]] = []
    if turns > 1 and rng.random() < 0.4:
        pairs.append((rng.choice(GREET_Q), _fill(rng.choice(GREET_A), p)))
    last = "greet" if pairs else ""
    while len(pairs) < turns:
        q, a, topic = _qa(rng, p)
        if topic == last:  # change topic, so it learns to answer the latest question
            continue
        last = topic
        pairs.append((q, a))
    if turns > 2 and rng.random() < 0.3:
        pairs.append((rng.choice(THANKS_Q), rng.choice(THANKS_A)))
    messages = [{"role": "system", "content": system_prompt(p)}]
    for q, a in pairs:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return messages


def with_system_prompt(chat: list[dict], rng: random.Random, rate: float = 0.5) -> list[dict]:
    """Give some ordinary chats BabyGPT's system prompt, so it never throws the model off."""
    if (chat and chat[0].get("role") == "system") or rng.random() >= rate:
        return chat
    return [{"role": "system", "content": SYSTEM_PROMPT}, *chat]


def _held_out() -> set[str]:
    """Chat-test prompts: never train on them, or the test measures memory, not skill."""
    from babygpt.eval.chat_suite import load_prompts

    return {_norm(p.get("prompt") or p["messages"][-1]["content"]) for p in load_prompts()}


def _norm(text: str) -> str:
    return text.lower().strip().rstrip("?.!")


def iter_conversations(n: int, seed: int) -> Iterator[list[dict[str, str]]]:
    rng = random.Random(seed)
    held_out = _held_out()
    made = 0
    while made < n:
        chat = conversation(rng)
        if any(m["role"] == "user" and _norm(m["content"]) in held_out for m in chat):
            continue
        made += 1
        yield chat
