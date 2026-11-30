import httpx

from prospectiq.ingest.download import ManifestRow, download_all, read_manifest, write_manifest


def test_download_caches_and_fills_page_count(synth_docs, tmp_path):
    pdf_bytes = synth_docs[0][0].read_bytes()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("bad.pdf"):
            return httpx.Response(200, content=b"<html>not a pdf</html>")
        return httpx.Response(200, content=pdf_bytes)

    manifest = tmp_path / "manifest.csv"
    write_manifest(
        manifest,
        [
            ManifestRow("acme", "Acme Ltd", "DRHP", "2025-06-01", "saas", "", "https://x/acme.pdf"),
            ManifestRow("bad", "Bad Ltd", "RHP", "2025-07-01", "nbfc", "", "https://x/bad.pdf"),
        ],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    paths = download_all(manifest, tmp_path / "raw", client=client, delay_s=0)
    assert [p.name for p in paths] == ["acme.pdf"]
    assert read_manifest(manifest)[0].page_count == "16"

    download_all(manifest, tmp_path / "raw", client=client, delay_s=0)
    assert calls.count("https://x/acme.pdf") == 1  # never re-downloaded
