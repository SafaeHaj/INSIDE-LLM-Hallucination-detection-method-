"""Rule-based question categories. The datasets do not label question types, so the rules are the
definition: they look at surface form only.

question_form (decided by the first question word, so "What did he do when she left?" is a what-question)
  yes_no              starts with an auxiliary verb (is, did, can ...)
  number_or_date      when, how many/much/old/long/far ..., what/which year/date/time/age/number ...
  explanation         why, or any other how
  entity              who, whom, whose, where, which, or what + name/city/country/person/company ...
  what                any other what
  other               no question word (short follow-ups such as "And then?")

gold_type (from the reference answer, so it is known only for evaluation)
  yes_no, number, short (at most 3 words), long (more than 3 words)

context_dependent (CoQA only)
  A later turn that has at most two words, starts with "and"/"or", or contains a third-person pronoun.
  The official prompt leaves out the conversation history, so such questions may be ambiguous to the
  model. This is a proxy: a pronoun can still be clear from the passage.
"""
import re

import pandas as pd

from .load import normalize_text

QUESTION_WORD = re.compile(r"\b(why|how|when|whom|whose|who|where|which|what)\b")
QUANTITY = re.compile(r"how (many|much|old|long|far|often|tall|big|large|high|fast)\b")
DATE_OR_NUMBER = re.compile(r"(what|which) (year|date|time|day|month|century|decade|age|percent|percentage|number)\b")
NAMED_THING = re.compile(r"what('s| is| was| were| are)? ?(the |his |her |its |their )?(first |last |full |real )?"
                         r"(name|names|city|country|state|town|person|company|place|nationality)\b")
YES_NO = re.compile(r"^(and |but |so |or )?(is|are|was|were|am|do|does|did|has|have|had|can|could|will|would|should|may|might|must)\b")
PRONOUN = re.compile(r"\b(he|she|it|they|him|her|them|his|hers|its|their|theirs|this|that|these|those)\b")
NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty "
                   "sixty seventy eighty ninety hundred thousand million billion once twice".split())


def question_form(question: str) -> str:
    q = question.lower().strip()
    if YES_NO.search(q):
        return "yes_no"
    first = QUESTION_WORD.search(q)
    if first is None:
        return "other"
    word, rest = first.group(), q[first.start():]
    if word == "when" or QUANTITY.match(rest) or DATE_OR_NUMBER.match(rest):
        return "number_or_date"
    if word in ("why", "how"):
        return "explanation"
    if word != "what" or NAMED_THING.match(rest):
        return "entity"
    return "what"


def gold_type(answer: str) -> str:
    words = normalize_text(answer).split()
    if words and words[0] in ("yes", "no") and len(words) <= 3:
        return "yes_no"
    if len(words) <= 3 and any(w in NUMBER_WORDS or re.search(r"\d", w) for w in words):
        return "number"
    return "short" if len(words) <= 3 else "long"


def context_dependent(question: str, turn: int) -> bool:
    q = question.lower().strip()
    return turn > 0 and (len(q.split()) <= 2 or q.startswith(("and ", "or ")) or bool(PRONOUN.search(q)))


def add_question_categories(df: pd.DataFrame, first_answers: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["question_form"] = df["question"].map(question_form)
    df["gold_type"] = [gold_type(a) for a in first_answers]
    if "turn" in df:
        df["context_dependent"] = ["context-dependent" if context_dependent(q, t) else "self-contained"
                                   for q, t in zip(df["question"], df["turn"])]
    return df
