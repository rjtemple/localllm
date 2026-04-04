from localllm.config import load_config


def test_safety_bypass_matches_money():
    from localllm.safety import should_bypass
    config = load_config()
    assert should_bypass("Can you send me $500 for the invoice?", config) is True


def test_safety_bypass_matches_deploy():
    from localllm.safety import should_bypass
    config = load_config()
    assert should_bypass("Deploy this to production now", config) is True


def test_safety_bypass_skips_normal():
    from localllm.safety import should_bypass
    config = load_config()
    assert should_bypass("Can you pick up milk on the way home?", config) is False


def test_should_preprocess_short_text():
    from localllm.safety import should_preprocess
    config = load_config()
    assert should_preprocess("hello", config) is False


def test_should_preprocess_long_text():
    from localllm.safety import should_preprocess
    config = load_config()
    long_text = "word " * 3000
    assert should_preprocess(long_text, config) is True


def test_should_preprocess_respects_bypass():
    from localllm.safety import should_preprocess
    config = load_config()
    long_text = "Send payment of " + "word " * 3000
    assert should_preprocess(long_text, config) is False
