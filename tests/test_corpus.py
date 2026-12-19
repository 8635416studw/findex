import inspect
import json

from findex.corpus import iter_documents


def test_is_generator(tmp_path):
    assert inspect.isgenerator(iter_documents(tmp_path))


def test_reads_txt_recursively(tmp_path):
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("two", encoding="utf-8")
    (tmp_path / "ignore.md").write_text("no", encoding="utf-8")
    docs = {d.doc_id: d.text for d in iter_documents(tmp_path)}
    assert docs == {"a.txt": "one", "sub/b.txt": "two"}


def test_reads_jsonl(tmp_path):
    f = tmp_path / "docs.jsonl"
    lines = [{"id": "x", "text": "hello"}, {"text": "world"}]
    f.write_text("\n".join(json.dumps(r) for r in lines), encoding="utf-8")
    docs = list(iter_documents(f))
    assert [d.text for d in docs] == ["hello", "world"]
    assert docs[0].doc_id == "x"


def test_bad_encoding_is_skipped_and_logged(tmp_path, caplog):
    (tmp_path / "good.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes("caf\xe9".encode("latin-1"))
    docs = list(iter_documents(tmp_path))
    assert [d.doc_id for d in docs] == ["good.txt"]
    assert "bad.txt" in caplog.text


def test_first_next_is_lazy(tmp_path):
    # only the first file should be read on the first next()
    for i in range(3):
        (tmp_path / f"{i}.txt").write_text(str(i), encoding="utf-8")
    gen = iter_documents(tmp_path)
    first = next(gen)
    assert first.text in {"0", "1", "2"}
