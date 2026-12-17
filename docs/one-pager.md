# PolicyPal: one-page summary

## Problem
People lose time searching long documents (course notes, company handbooks, policies, manuals) for one answer, and general AI chatbots answer confidently even when they are wrong or the answer is not in the documents at all.

## What PolicyPal does
You load a set of PDFs. People ask questions in a chat window and get a short answer **with the document and page it came from**, so they can check it. If the documents don't contain the answer, PolicyPal says so instead of guessing. An assistant mode can also act on simple requests, such as adding an item to a to-do list. It was built and tested on 12 lectures of a university course (433 slides), and works with any text PDFs.

## Results (40 test questions, free local AI model)
- **Finds the right page:** 100% of the time it is among the 5 pages used for the answer.
- **Correctness:** 0.68 out of 1 on a small free model running on a laptop, below the 0.80 target. The paid Claude model is expected to close the gap; that comparison is the next step.
- **Cost per question:** free locally; about **$0.00013 with Claude**, or roughly 7,000 questions per dollar.

It refused all 5 off-topic questions and resisted all 5 attempts to make it break its rules.

## Risks and controls
- **Wrong answers:** every answer cites its page; answers without a valid source are withheld; quality is re-measured on the same 40 questions after every change.
- **Manipulation ("ignore your instructions"):** rules in the AI's instructions, tested on every evaluation run.
- **Personal data:** documents stay on your machine (or with the AI provider, if Claude is used); logs hide emails, phone numbers and reference numbers.
- **Abuse and cost:** limits on question length, requests per minute and answer length.

## What it would take to go to production
A login and per-user data separation; deployment on a cloud server with managed secrets and monitoring; test questions written and checked by people who know the documents; a run on the paid model to confirm quality and speed (the local model takes about 30 seconds per answer); and a review of the documents' licensing and sensitivity before loading them.

## Recommendation
Suitable now for a **pilot** with a small group and non-sensitive documents, using the paid model. Measure correctness on a question set written by the document owners before wider use.
