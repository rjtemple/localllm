def test_classify_prompt_exists():
    from localllm.prompts import CLASSIFY
    assert "category" in CLASSIFY.lower() or "classify" in CLASSIFY.lower()
    assert len(CLASSIFY) > 20


def test_summarize_prompt_exists():
    from localllm.prompts import SUMMARIZE
    assert "summar" in SUMMARIZE.lower()
    assert len(SUMMARIZE) > 20


def test_compress_prompt_exists():
    from localllm.prompts import COMPRESS
    assert "compress" in COMPRESS.lower() or "dense" in COMPRESS.lower()
    assert len(COMPRESS) > 20
