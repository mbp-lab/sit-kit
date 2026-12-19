from sit_kit.utils.logging import setup_logger, CtxAdapter

def test_logger_and_adapter(tmp_path):
    logger = setup_logger("t", tmp_path / "t.log")
    log = CtxAdapter(logger, {"dataset":"D","id":"X","clip":"2"})
    log.info("hello")
    text = (tmp_path / "t.log").read_text()
    assert "hello" in text and "dataset=D id=X clip=2" in text


def test_file_only_logging_is_opt_in(tmp_path, capsys):
    logger = setup_logger("synthetic", tmp_path / "test.log", console=False)
    logger.warning("restricted")
    assert not capsys.readouterr().out
    assert "restricted" in (tmp_path / "test.log").read_text()
    logger = setup_logger("synthetic", tmp_path / "test.log")
    logger.info("visible")
    assert "visible" in capsys.readouterr().out
