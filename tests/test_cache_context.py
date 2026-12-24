"""The cache compares the latest question by meaning and everything before it exactly."""

from app.cache import context_fingerprint, embedding_text

SHOP = ("You are the customer support assistant for ShopKart, an online store selling electronics and clothing "
        "across India. Answer customers' questions politely and briefly. If you do not know a store-specific "
        "detail, explain the usual process and suggest contacting the support team by chat or email.")
BANK = "You are the support assistant for a bank. Answer briefly."


def chat(client, system, question, team="support"):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return client.post("/v1/chat/completions", headers={"X-Team": team},
                       json={"model": "large", "messages": messages})


def test_shared_system_prompt_does_not_make_different_questions_match(client, fake_llm):
    chat(client, SHOP, "Do you offer student discounts?")
    second = chat(client, SHOP, "How do I reset my password?")
    # Before the fix these scored 0.944 with the test embedder: a wrong answer from the cache.
    assert second.headers["X-Gateway-Cache"] == "MISS"
    assert len(fake_llm.calls) == 2


def test_same_question_and_same_system_prompt_still_hits(client):
    chat(client, SHOP, "How do I reset my password please")
    assert chat(client, SHOP, "How do I reset my password please").headers["X-Gateway-Cache"] == "HIT"


def test_same_question_under_a_different_system_prompt_misses(client):
    chat(client, SHOP, "How do I reset my password please")
    assert chat(client, BANK, "How do I reset my password please").headers["X-Gateway-Cache"] == "MISS"
    assert chat(client, None, "How do I reset my password please").headers["X-Gateway-Cache"] == "MISS"


def test_earlier_turns_must_match_exactly():
    a = [{"role": "user", "content": "I bought a phone."}, {"role": "assistant", "content": "Great!"},
         {"role": "user", "content": "How do I return it?"}]
    b = [{"role": "user", "content": "I bought a sofa."}, {"role": "assistant", "content": "Great!"},
         {"role": "user", "content": "How do I return it?"}]
    assert embedding_text(a) == embedding_text(b) == "user: How do I return it?"
    assert context_fingerprint(a) != context_fingerprint(b)  # "it" means different things


def test_single_question_has_empty_context_and_training_format():
    messages = [{"role": "user", "content": "What is a primary key?"}]
    assert context_fingerprint(messages) == ""
    assert embedding_text(messages) == "user: What is a primary key?"
