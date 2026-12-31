from tools.web_search import search_web
from tools.academic_search import search_arxiv
from tools.pdf_parser import parse_pdf

print("=== 1. Testing Web Search ===")
web_hits = search_web("LangGraph multi-agent orchestration", max_results=2)
for hit in web_hits:
    print(f"[{hit['fetch_status']}] {hit['title']} -> {hit['url_or_path']}")
    if hit["error"]:
        print(f"   Error: {hit['error']}")

print("\n=== 2. Testing arXiv Search ===")
arxiv_hits = search_arxiv("large language model agent verification", max_results=2)
for hit in arxiv_hits:
    print(f"[{hit['fetch_status']}] ({hit['published_date']}) {hit['title']}")
    if hit["error"]:
        print(f"   Error: {hit['error']}")

print("\n=== 3. Testing PDF Parser (Intentional Bad Path) ===")
bad_pdf = parse_pdf("does_not_exist.pdf")
print(bad_pdf)

# If you have a sample PDF locally, uncomment to test:
# print("\n=== 4. Testing PDF Parser (Real PDF) ===")
# real_pdf = parse_pdf("sample.pdf")
# print(f"Extracted {len(real_pdf)} pages. Page 1 preview: {real_pdf[0]['text'][:150]}...")
