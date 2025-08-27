from sit_kit.utils.logging import setup_logger, CtxAdapter

def test_logger_and_adapter(tmp_path):
    logger = setup_logger("t", tmp_path / "t.log")
    log = CtxAdapter(logger, {"dataset":"D","id":"X","clip":"2"})
    log.info("hello")
    text = (tmp_path / "t.log").read_text()
    assert "hello" in text and "dataset=D id=X clip=2" in text
