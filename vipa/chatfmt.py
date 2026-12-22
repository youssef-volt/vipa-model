"""The chat template, in one place, used by the data builder and by sampling.

The tokenizer is byte level and has no special tokens, and we are not adding
any: adding rows to the embedding would change the checkpoint shape and the
vocabulary the base model was trained with. So the template is ordinary text
that the tokenizer already knows how to encode.

"المستخدم: " and "المساعد: " cost 2 tokens each (they are single BPE tokens
plus the colon), which is about as cheap as a marker can get without touching
the vocabulary. A turn costs 7 tokens of overhead: both tags plus the space and
the newline.

Every training example is rendered as

    المستخدم: <prompt>
    المساعد: <response>
    <next example ...>

so the model learns both halves of the job: after "المساعد: " produce an
answer, and after the answer end the turn (the newline) instead of rambling on
into the next user turn.
"""
USER = "المستخدم: "
ASSIST = "\nالمساعد: "
END = "\n"

# Generation stops here: the model has started a new user turn, so the answer
# is over. This is the same string the training stream uses between examples.
STOP = "المستخدم:"


def prompt_text(prompt):
    """What the model sees before it answers."""
    return USER + prompt.strip() + ASSIST


def response_text(response):
    """What the model is scored on: the answer plus the end-of-turn newline."""
    return response.strip() + END


def example_text(prompt, response):
    return prompt_text(prompt) + response_text(response)


def strip_answer(text):
    """Cut a generated continuation back to just the answer."""
    i = text.find(STOP)
    if i >= 0:
        text = text[:i]
    return text.strip()
