import doctest
from pathlib import Path


def test_run(monkeypatch):
	readme = Path(__file__).resolve().parents[1] / 'README.rst'
	monkeypatch.chdir(readme.parent)
	results = doctest.testfile(str(readme), module_relative=False, encoding='utf-8')

	assert results.failed == 0
	assert results.attempted > 0
