"""Check internal links against the actual GitHub Pages build, including section IDs."""

import re
import tomllib
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE = Path("site")
PROJECT = tomllib.loads(Path("zensical.toml").read_text(encoding="utf-8"))["project"]
BASE = PROJECT["site_url"]


class Page(HTMLParser):
    def __init__(self, path: Path):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "id":
                self.ids.add(value)
            if value and name in {"href", "src"}:
                self.links.add(value)


def check_repository_page(path, targets, errors):
    content = path.read_text(encoding="utf-8")
    links = set(re.findall(r'(?:(?:href|src)="|\]\()([^")]+)', content))
    headings = {
        title.lower().replace(" ", "-") for title in re.findall(r"^## (.+)$", content, re.M)
    }
    for link in links:
        if link.startswith(BASE):
            targets.append((str(path), link))
        elif link.startswith("#"):
            if link[1:] not in headings:
                errors.append(f"{path} -> {link}")
        elif not urlsplit(link).scheme and not (path.parent / urlsplit(link).path).exists():
            errors.append(f"{path} -> {link}")


def main():
    pages = {path: Page(path) for path in SITE.rglob("*.html")}
    errors = []
    targets = []
    for path in ("README.md", ".github/CONTRIBUTING.md", ".github/SECURITY.md"):
        check_repository_page(Path(path), targets, errors)
    for path, page in pages.items():
        source = path.relative_to(SITE).as_posix()
        for link in page.links:
            target = urljoin(BASE + source, link)
            if target.startswith(BASE):
                targets.append((source, target))
            elif urlsplit(target).netloc == urlsplit(BASE).netloc:
                errors.append(f"{source} -> {link} leaves the project path")

    for source, target in targets:
        url = urlsplit(target.removeprefix(BASE))
        path = SITE / unquote(url.path)
        if path.is_dir():
            path /= "index.html"
        if not path.is_file() or (
            url.fragment and (path not in pages or unquote(url.fragment) not in pages[path].ids)
        ):
            errors.append(f"{source} -> {target}")

    home_links = {urljoin(BASE, link) for link in pages[SITE / "index.html"].links}
    for doc in Path("docs").rglob("*.md"):
        route = doc.relative_to("docs").with_suffix("")
        if route.name == "index":
            route = route.parent
        if SITE / route / "index.html" not in pages:
            errors.append(f"Missing page for {doc}")
        href = urljoin(BASE, route.as_posix() + "/")
        if href not in home_links:
            errors.append(f"Missing navigation link for {doc}")

    if errors:
        raise SystemExit("\n".join(sorted(set(errors))))
    print(f"Checked {len(pages)} HTML files and {len(targets)} internal links and assets.")


if __name__ == "__main__":
    main()
