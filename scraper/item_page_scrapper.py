from playwright.sync_api import sync_playwright
try:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError, ServerSelectionTimeoutError
except ModuleNotFoundError:  # pragma: no cover
    MongoClient = None
    PyMongoError = Exception
    ServerSelectionTimeoutError = Exception
import uuid
import re
import time
import os
import sys
import json

# =========================
# CONFIG
# =========================
BASE_URL = "https://shop.kingarthurbaking.com"
LIST_URL = BASE_URL + "/mixes"

# Single list URL with high limit; all 123 product links appear here.
MIXES_LIST_URLS = [BASE_URL + "/mixes?limit=200"]

DEBUG = os.getenv("SCRAPER_DEBUG", "").strip().lower() in {"1", "true", "yes", "y", "on"}

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "baking"
COLLECTION_NAME = "products"

# =========================
# MONGODB SETUP
# =========================
MONGO_URI = os.getenv("MONGODB_URI", MONGO_URI)

def get_collection():
    if MongoClient is None:
        return None
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]
        collection.create_index("url", unique=True)
        return collection
    except (ServerSelectionTimeoutError, PyMongoError):
        return None

# =========================
# HELPERS
# =========================
def safe_text(page, selector):
    try:
        el = page.query_selector(selector)
        return el.inner_text().strip() if el else None
    except:
        return None

def safe_attr(page, selector, attr):
    try:
        el = page.query_selector(selector)
        return el.get_attribute(attr) if el else None
    except:
        return None

def _safe_meta_content(page, selector):
    try:
        el = page.query_selector(selector)
        if not el:
            return None
        v = el.get_attribute("content")
        return v.strip() if v else None
    except Exception:
        return None

def _extract_rating(page):
    # Prefer structured data when available.
    try:
        jsonld_texts = page.eval_on_selector_all(
            "script[type='application/ld+json']",
            "els => els.map(e => e.textContent).filter(Boolean)",
        )
    except Exception:
        jsonld_texts = []

    def _walk_for_aggregate_rating(obj):
        if isinstance(obj, dict):
            if "aggregateRating" in obj:
                return obj.get("aggregateRating")
            for v in obj.values():
                r = _walk_for_aggregate_rating(v)
                if r is not None:
                    return r
        elif isinstance(obj, list):
            for it in obj:
                r = _walk_for_aggregate_rating(it)
                if r is not None:
                    return r
        return None

    for txt in jsonld_texts:
        s = (txt or "").strip()
        if not s:
            continue
        try:
            parsed = json.loads(s)
        except Exception:
            continue
        agg = _walk_for_aggregate_rating(parsed)
        if isinstance(agg, dict):
            rating_value = agg.get("ratingValue")
            review_count = agg.get("reviewCount")
            try:
                rating = float(rating_value) if rating_value is not None else None
            except Exception:
                rating = None
            try:
                count = int(review_count) if review_count is not None else None
            except Exception:
                count = None
            if rating is not None:
                return rating, count

    # Fallback: parse visible text like "5 out of 5 stars".
    try:
        text = page.inner_text("body")
        m = re.search(r"([0-9]+(?:\\.[0-9]+)?)\\s*out\\s*of\\s*[0-9]+\\s*stars", text, re.IGNORECASE)
        rating = float(m.group(1)) if m else None
        m2 = re.search(r"\\b(\\d+)\\s+reviews\\b", text, re.IGNORECASE)
        count = int(m2.group(1)) if m2 else None
        return rating, count
    except Exception:
        return None, None

def _extract_product_number(page):
    # King Arthur item pages typically show a product number like "#400277".
    try:
        body_text = page.inner_text("body")
    except Exception:
        body_text = ""

    # Prefer a standalone line like "#400277"
    for line in body_text.split("\n"):
        s = line.strip()
        m = re.match(r"^#\s*(\d{3,})\s*$", s)
        if m:
            return m.group(1)

    # Fallback: find all occurrences and pick the "most plausible" (longest).
    matches = re.findall(r"#\s*(\d{3,})", body_text)
    if matches:
        matches.sort(key=len, reverse=True)
        return matches[0]

    return None

# Known filter dimension values on the Mixes page (for mapping into the 5 filter fields).
DIETARY_VALUES = {"gluten-free", "keto"}
COLLECTION_PREFIX = "Collections/"


def _extract_five_filters(page):
    """
    Extract the 5 filter dimensions from the product page into separate fields.
    Source: .productView data-product-category and data-kab-category.
    Returns a dict with keys: category, type, flavor, collection, dietary.
    Each value is a list of strings (filter values for that dimension).
    """
    pv = page.query_selector(".productView")
    if not pv:
        return {
            "category": [],
            "type": [],
            "flavor": [],
            "collection": [],
            "dietary": [],
        }

    mix_values = []
    collection_values = []
    dietary_values = []

    try:
        kab = pv.get_attribute("data-kab-category") or ""
        if kab and "/" in kab:
            _, rest = kab.split("/", 1)
            rest = rest.strip()
            if rest:
                mix_values.append(rest)
    except Exception:
        pass

    try:
        cats = pv.get_attribute("data-product-category") or ""
        for part in [p.strip() for p in cats.split(",")]:
            if not part:
                continue
            if part.startswith(COLLECTION_PREFIX):
                val = part[len(COLLECTION_PREFIX) :].strip()
                if val and val not in collection_values:
                    collection_values.append(val)
            elif re.match(r"^Mixes/(.+)$", part):
                m = re.match(r"^Mixes/(.+)$", part)
                val = m.group(1).strip()
                if val and val not in mix_values:
                    mix_values.append(val)
                low = val.lower()
                if low in DIETARY_VALUES or "gluten-free" in low or "keto" in low:
                    if val not in dietary_values:
                        dietary_values.append(val)
            low = part.lower()
            if "gluten-free" in low or low == "keto":
                if part not in dietary_values:
                    dietary_values.append(part)
    except Exception:
        pass

    dietary_set = {d.lower() for d in dietary_values}
    category = []
    type_vals = []
    flavor_vals = []
    for i, v in enumerate(mix_values):
        if v.lower() in dietary_set:
            continue
        if i == 0:
            category.append(v)
        elif i == 1:
            type_vals.append(v)
        elif i == 2:
            flavor_vals.append(v)
        else:
            type_vals.append(v)

    return {
        "category": category,
        "type": type_vals,
        "flavor": flavor_vals,
        "collection": collection_values,
        "dietary": dietary_values,
    }


def _extract_species(page):
    """Primary category (first category filter value) for backward-compat."""
    five = _extract_five_filters(page)
    return five["category"][:1] if five["category"] else []


def _extract_tags(page):
    """
    Extract badge-like tags shown near the product name (e.g. New, Best Seller, Sale).
    Returns a list of tag strings.
    """
    tags = []
    known = {
        "new",
        "best seller",
        "sale",
        "clearance",
        "limited",
        "limited time",
        "exclusive",
    }

    # 1) Try visible badge elements near the title / product view.
    try:
        candidates = page.query_selector_all(
            ".productView .badge, .productView [class*='badge'], .productView [class*='label']"
        )
        for el in candidates:
            try:
                txt = (el.inner_text() or "").strip()
            except Exception:
                txt = ""
            txt = re.sub(r"\s+", " ", txt).strip()
            if not txt or len(txt) > 25:
                continue
            if txt.lower() in known:
                tags.append(txt)
    except Exception:
        pass

    # 2) Fallback: map "Collections/..." categories.
    try:
        pv = page.query_selector(".productView")
        cats = pv.get_attribute("data-product-category") if pv else ""
        cats_l = cats.lower()
        if "collections/new products" in cats_l:
            tags.append("New")
        if "collections/best sellers" in cats_l:
            tags.append("Best Seller")
        if "collections/sale" in cats_l:
            tags.append("Sale")
    except Exception:
        pass

    # De-dupe preserving order
    out = []
    seen = set()
    for t in tags:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out

def _extract_description(page):
    # The real description is inside the "Product information" section.
    # We click "Description" and read the associated panel.
    selectors = [
        "button:has-text('Description')",
        "[role='tab']:has-text('Description')",
        "summary:has-text('Description')",
        "a:has-text('Description')",
    ]

    for sel in selectors:
        try:
            el = page.query_selector(sel)
            if not el or not el.is_visible():
                continue
            try:
                el.click(timeout=1500)
                page.wait_for_timeout(600)
            except Exception:
                pass

            # If the element controls a specific panel, prefer that.
            panel_id = el.get_attribute("aria-controls")
            if panel_id:
                panel = page.query_selector(f"#{panel_id}")
                if panel:
                    txt = panel.inner_text().strip()
                    if txt:
                        return txt

            # Common patterns: visible tabpanel / expanded accordion region.
            for panel_sel in [
                "div[role='tabpanel']:visible",
                "section[role='region']:visible",
                "div[aria-expanded='true']:visible",
                "div:has(h3:text('Description')):visible",
            ]:
                panel = page.query_selector(panel_sel)
                if panel:
                    txt = panel.inner_text().strip()
                    if txt and "Description" in txt:
                        # Strip the leading "Description" label when present.
                        txt = re.sub(r"^Description\\s*", "", txt).strip()
                    if txt:
                        return txt
        except Exception:
            continue

    # Fallback: look for a description heading and use the nearest container text.
    try:
        heading = page.query_selector("text=Description")
        if heading:
            container = heading.evaluate_handle("node => node.parentElement")
            if container:
                txt = container.inner_text().strip()
                txt = re.sub(r"^Description\\s*", "", txt).strip()
                if txt:
                    return txt
    except Exception:
        pass

    return None

def _extract_ingredients_nutrition_allergens(page):
    # Click the "Ingredients, Nutrition, and Allergens" panel and extract its text.
    selectors = [
        "button:has-text('Ingredients, Nutrition, and Allergens')",
        "[role='tab']:has-text('Ingredients, Nutrition, and Allergens')",
        "summary:has-text('Ingredients, Nutrition, and Allergens')",
        "a:has-text('Ingredients, Nutrition, and Allergens')",
        # Sometimes label varies slightly
        "button:has-text('Ingredients, Nutrition')",
        "[role='tab']:has-text('Ingredients, Nutrition')",
    ]

    for sel in selectors:
        try:
            el = page.query_selector(sel)
            if not el or not el.is_visible():
                continue
            try:
                el.click(timeout=1500)
                page.wait_for_timeout(700)
            except Exception:
                pass

            panel_id = el.get_attribute("aria-controls")
            if panel_id:
                panel = page.query_selector(f"#{panel_id}")
                if panel:
                    txt = panel.inner_text().strip()
                    if txt:
                        return txt

            for panel_sel in [
                "div[role='tabpanel']:visible",
                "section[role='region']:visible",
            ]:
                panel = page.query_selector(panel_sel)
                if panel:
                    txt = panel.inner_text().strip()
                    if txt and "Ingredients" in txt:
                        return txt
        except Exception:
            continue

    return None

def extract_section_text(page, keyword):
    try:
        el = page.query_selector(f"text={keyword}")
        if el:
            parent = el.evaluate_handle("node => node.parentElement")
            return parent.inner_text().strip()
    except:
        pass
    return None

def extract_related(page, section_title):
    results = []
    try:
        section = page.query_selector(f"text={section_title}")
        if section:
            container = section.evaluate_handle("node => node.parentElement.parentElement")
            items = container.query_selector_all("a[href^='/items/']")

            for item in items:
                name = item.inner_text().strip()
                if name:
                    results.append(name)
    except:
        pass
    return list(set(results))

def _parse_price_value(text):
    if not text:
        return None
    # Examples seen: "$8.95", "From $8.95", "$8.95 - $10.95"
    m = re.search(r"(\d+(?:\.\d{1,2})?)", text.replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None

def _extract_price_text(page):
    # Try specific selectors first; fall back to "any visible element with $ + digits".
    selectors = [
        "[data-test='price']",
        "[data-test='sale-price']",
        "[data-test='regular-price']",
        "[itemprop='price']",
        "meta[itemprop='price']",
        "[data-testid*='price']",
        "[class*='price']",
    ]

    for sel in selectors:
        try:
            el = page.query_selector(sel)
            if not el:
                continue
            # meta tags store price in `content`
            if sel.startswith("meta"):
                content = el.get_attribute("content")
                if content:
                    return content.strip()
                continue
            txt = el.inner_text().strip()
            if txt and any(ch.isdigit() for ch in txt):
                return txt
        except Exception:
            continue

    try:
        # Last resort: scan visible text nodes for a price-looking substring.
        body_text = page.inner_text("body")
        for line in body_text.split("\n"):
            s = line.strip()
            if "$" in s and any(ch.isdigit() for ch in s) and len(s) <= 80:
                return s
    except Exception:
        pass

    return None

def _maybe_accept_cookies(page):
    # Best-effort: cookie banners can block interaction / lazy loading.
    candidates = [
        "button:has-text('Accept')",
        "button:has-text('Accept all')",
        "button:has-text('I agree')",
        "button:has-text('Allow all')",
        "button:has-text('OK')",
    ]
    for sel in candidates:
        try:
            btn = page.query_selector(sel)
            if btn and btn.is_visible():
                btn.click(timeout=1000)
                page.wait_for_timeout(500)
                return
        except Exception:
            continue

def _discover_product_links(page):
    # Pull all anchors and filter by common product URL patterns.
    hrefs = page.eval_on_selector_all(
        "a[href]",
        "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
    )
    product_hrefs = set()
    for href in hrefs:
        if href.startswith("http"):
            # keep only same-origin product pages
            if not href.startswith(BASE_URL):
                continue
            path = href[len(BASE_URL) :]
        else:
            path = href

        # Likely product pages
        if re.search(r"^/items/[^/]+/?$", path):
            product_hrefs.add(BASE_URL + path)
        elif re.search(r"^/products?/[^/]+/?$", path):
            product_hrefs.add(BASE_URL + path)
        elif re.search(r"^/shop/[^/]+/?$", path):
            product_hrefs.add(BASE_URL + path)

    if DEBUG:
        print(f"DEBUG: total anchors={len(hrefs)}")
        sample = sorted(set(hrefs))[:25]
        print("DEBUG: sample hrefs:", sample)
        print(f"DEBUG: discovered product links={len(product_hrefs)}")

    return sorted(product_hrefs)

# =========================
# STEP 1: GET PRODUCT LINKS (from all mix list pages)
# =========================
def get_product_links(page):
    """
    Visit every URL in MIXES_LIST_URLS (main mixes + all sub-pages), discover
    product links on each, and return a deduplicated sorted list for MongoDB.
    """
    all_links = set()
    for i, list_url in enumerate(MIXES_LIST_URLS):
        if DEBUG:
            print(f"DEBUG: loading list page {i+1}/{len(MIXES_LIST_URLS)}: {list_url}")
        page.goto(list_url, wait_until="domcontentloaded")
        try:
            page.wait_for_load_state("networkidle", timeout=30000)
        except Exception:
            pass
        _maybe_accept_cookies(page)
        # Scroll to trigger lazy-loading of product cards.
        for _ in range(10):
            page.mouse.wheel(0, 6000)
            page.wait_for_timeout(800)
        links = _discover_product_links(page)
        all_links.update(links)
        page.wait_for_timeout(500)

    return sorted(all_links)

# =========================
# STEP 2: SCRAPE PRODUCT PAGE
# =========================
def scrape_product(page, url):
    page.goto(url, wait_until="domcontentloaded")
    try:
        page.wait_for_load_state("networkidle", timeout=30000)
    except Exception:
        pass
    # Ensure key content is present before scraping.
    try:
        page.wait_for_selector("h1", timeout=15000)
    except Exception:
        pass
    _maybe_accept_cookies(page)

    # html = page.content()
    # print(html[:2000])  # first 2000 chars

    data = {}

    data["id"] = str(uuid.uuid4())
    data["url"] = url

    # Core: 5 filter dimensions (category, type, flavor, collection, dietary) for DB filtering
    five_filters = _extract_five_filters(page)
    data["category"] = five_filters["category"]
    data["type"] = five_filters["type"]
    data["flavor"] = five_filters["flavor"]
    data["collection"] = five_filters["collection"]
    data["dietary"] = five_filters["dietary"]
    data["species"] = five_filters["category"][:1] if five_filters["category"] else []  # backward-compat
    data["name"] = safe_text(page, "h1")
    data["tags"] = _extract_tags(page)
    data["product_number"] = _extract_product_number(page)
    price_text = _extract_price_text(page)
    data["price_raw"] = price_text
    data["price"] = _parse_price_value(price_text)  # numeric, no "$"
    rating, review_count = _extract_rating(page)
    data["rating"] = rating
    data["review_count"] = review_count

    # Image
    data["image"] = (
        _safe_meta_content(page, "meta[property='og:image']")
        or _safe_meta_content(page, "meta[name='twitter:image']")
        or safe_attr(page, "main img[src^='http']", "src")
    )

    # Description (panel text may also contain a "Details:" subsection)
    description_panel_text = _extract_description(page)
    description_text = (
        description_panel_text
        or _safe_meta_content(page, "meta[property='og:description']")
        or _safe_meta_content(page, "meta[name='description']")
        or safe_text(page, "main p")
    )
    if description_text and "\nDetails:\n" in description_text:
        description_text = description_text.split("\nDetails:\n", 1)[0].strip()
    data["description"] = description_text

    # Sections
    data["ingredients"] = (
        _extract_ingredients_nutrition_allergens(page)
        or extract_section_text(page, "Ingredients")
    )
    data["specs"] = extract_section_text(page, "Specs")

    # Details: prefer the "Details:" subsection inside the description panel when present
    details_text = extract_section_text(page, "Details")
    if description_panel_text and "Details:" in description_panel_text:
        m = re.search(r"\nDetails:\n(.+)$", description_panel_text, flags=re.DOTALL)
        if m:
            details_text = m.group(1).strip()
    data["details"] = details_text

    # Move `contains` -> `specs` and omit `contains` field entirely
    contains_text = extract_section_text(page, "Contains")
    if contains_text:
        data["specs"] = contains_text

    # Related products
    data["you_may_also_like"] = extract_related(page, "You may also like")
    data["also_bought"] = extract_related(page, "Bakers also bought")

    return data

# =========================
# STEP 3: SAVE TO MONGO
# =========================
def save_to_mongo(data):
    collection = get_collection()
    if collection is None:
        print(
            "MongoDB isn't reachable (or `pymongo` isn't installed); skipping DB write. "
            "Activate your venv / install `pymongo`, then set `MONGODB_URI` "
            f"(currently `{MONGO_URI}`) or start MongoDB on `localhost:27017`."
        )
        return
    try:
        url = data.get("url")
        if not url:
            print(f"Skipped: {data.get('name', '?')} (no url)")
            return
        result = collection.replace_one({"url": url}, data, upsert=True)
        if result.upserted_id:
            print(f"Inserted: {data['name']}")
        else:
            print(f"Updated: {data['name']}")
    except Exception as e:
        print(f"Skipped: {data.get('name', '?')} ({e})")

# =========================
# MAIN PIPELINE
# =========================
def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1365, "height": 900},
            locale="en-US",
        )
        context.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined});")
        page = context.new_page()

        # Single-item test mode:
        # - `python scraper/item_page_scrapper.py <item_url>`
        # - or set `ITEM_URL` env var
        item_url = None
        if len(sys.argv) > 1 and sys.argv[1].strip():
            item_url = sys.argv[1].strip()
        else:
            item_url = os.getenv("ITEM_URL")

        if item_url:
            print(f"Scraping single item: {item_url}")
            data = scrape_product(page, item_url)
            print("Scraped data:", data)
            # Set `NO_DB=1` to skip writing.
            if os.getenv("NO_DB", "").strip().lower() in {"1", "true", "yes", "y", "on"}:
                print("NO_DB is set; skipping DB write.")
            else:
                save_to_mongo(data)
            context.close()
            browser.close()
            print("Done ✅")
            return

        print("Collecting product links...")
        links = get_product_links(page)
        print(f"Found {len(links)} products")

        for i, link in enumerate(links):
            print(f"[{i+1}/{len(links)}] Scraping {link}")

            try:
                data = scrape_product(page, link)
                save_to_mongo(data)
            except Exception as e:
                print(f"Error scraping {link}: {e}")

        context.close()
        browser.close()

    print("Done ✅")

# =========================
# RUN
# =========================
if __name__ == "__main__":
    main()