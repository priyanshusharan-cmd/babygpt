# BabyGPT privacy policy

_Last updated: 23 December 2026_

This policy covers BabyGPT, a small language model with a chat app that you run on your own computer. It says what is collected, why, where it goes and how to delete it.

[Terms and conditions](TERMS_AND_CONDITIONS.md) · [User manual](USER_MANUAL.md) · [Back to the README](../README.md)

## At a glance

|  |  |
|---|---|
| **Account** | None |
| **Your chats** | Saved on the computer that runs it |
| **Sent to an AI company** | Nothing |
| **Used for training** | Never |

## Contents

1. [Who this covers](#1-who-this-covers)
2. [What is handled, and why](#2-what-is-handled-and-why)
3. [Services that receive data](#3-services-that-receive-data)
4. [Cookies and tracking](#4-cookies-and-tracking)
5. [If someone else runs it](#5-if-someone-else-runs-it)
6. [How to delete your data](#6-how-to-delete-your-data)
7. [Your rights](#7-your-rights)
8. [Security](#8-security)
9. [Children](#9-children)
10. [If you run your own copy](#10-if-you-run-your-own-copy)
11. [Changes to this policy](#11-changes-to-this-policy)
12. [Contact](#12-contact)

---

## 1. Who this covers

BabyGPT is made by Priyanshu Sharan. It is a free, open-source project, not a company. “You” means anyone who uses it.

## 2. What is handled, and why

| What | Why | Where, and for how long |
|---|---|---|
| Your messages and the replies | To show your chat history | A file, `out/chats.db`, on the computer that runs the server |
| Your IP address | To limit how fast messages can be sent | The server’s memory |
| Searches in Wikipedia | To answer from a source | Nowhere. The index is on your computer. |

Nothing else is collected on purpose. Data is never sold, and never used for advertising.

## 3. Services that receive data

| Service | What it does and receives | Its policy |
|---|---|---|
| GitHub | Serves the models you download | [Read it](https://docs.github.com/site-policy/privacy-policies/github-privacy-statement) |
| Hugging Face | Serves the text for the search index and for training | [Read it](https://huggingface.co/privacy) |

These companies follow their own policies and may process data in other countries. BabyGPT doesn’t control how long they keep their logs.

## 4. Cookies and tracking

There are no advertising cookies, no analytics and no trackers.

## 5. If someone else runs it

The server has no accounts. **Anyone who can open it can read and delete every chat.** Don’t type anything private into a copy that you don’t control.

## 6. How to delete your data

- Point at a chat and press ✕.
- Or stop the server and delete `out/chats.db`.

## 7. Your rights

Depending on where you live, you can ask to see, correct, receive or delete your personal data, to limit its use, or to complain to a data protection authority. In India these rights come from the Digital Personal Data Protection Act, 2023, and in the European Union from the GDPR. Where BabyGPT holds no personal data about you, there may be nothing to hand over or delete.

## 8. Security

Reasonable care is taken, such as encrypted connections to the hosted version and as little stored data as possible. No system is perfectly safe. If you find a weakness, please report it privately before you tell others.

## 9. Children

BabyGPT is not aimed at children, and doesn’t knowingly collect their personal data. Anyone under 18 should use it with a parent, guardian or teacher.

## 10. If you run your own copy

BabyGPT is open source. Whoever runs a copy is responsible for the data in it. This policy describes the original version, not copies run or changed by others.

## 11. Changes to this policy

When BabyGPT starts to handle data differently, this page changes and gets a new date. Earlier versions stay in the [history of this file](https://github.com/priyanshusharan-cmd/babygpt/commits/main/docs/PRIVACY_POLICY.md).

## 12. Contact

Open an issue at [github.com/priyanshusharan-cmd/babygpt/issues](https://github.com/priyanshusharan-cmd/babygpt/issues). Issues are public, so don’t include private information.
