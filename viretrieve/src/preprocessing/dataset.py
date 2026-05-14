from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import json
import random
import os
import re
import time
import zipfile
import tarfile


class HuggingFaceDatasetLoader:
    """
    Loader for HuggingFace datasets via the datasets-server API.

    Supports downloading Vietnamese QA datasets like UIT-ViQuAD2.0.
    """

    DATASET_URL = "https://datasets-server.huggingface.co/rows"
    INFO_URL = "https://datasets-server.huggingface.co/info"

    def __init__(self, dataset_name: str = "taidng/UIT-ViQuAD2.0"):
        self.dataset_name = dataset_name
        self.split = "train"
        self.total_rows = 0
        self._rows_cache: List[Dict[str, Any]] = []

    def get_info(self) -> Dict:
        """Get dataset info including total rows."""
        try:
            import requests
            url = f"{self.INFO_URL}?dataset={self.dataset_name}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()
            self.total_rows = data.get('dataset', {}).get('num_rows', {}).get('train', 0)
            return data
        except Exception as e:
            print(f"Error getting dataset info: {e}")
            return {}

    def fetch_rows(self, offset: int = 0, length: int = 100) -> List[Dict]:
        """
        Fetch rows from the dataset.

        Args:
            offset: Starting row index
            length: Number of rows to fetch (max 100 per request)

        Returns:
            List of row dictionaries
        """
        try:
            import requests
            url = (f"{self.DATASET_URL}?dataset={self.dataset_name}"
                   f"&config=default&split={self.split}"
                   f"&offset={offset}&length={length}")
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            data = response.json()
            return data.get('rows', [])
        except Exception as e:
            print(f"Error fetching rows: {e}")
            return []

    def load(self, max_rows: int = None) -> List[Document]:
        """
        Load dataset and convert to Document objects.

        For UIT-ViQuAD2.0:
        - context + title -> Document content
        - question -> stored for evaluation (queries)

        Args:
            max_rows: Maximum rows to load (None = all)

        Returns:
            List of Document objects
        """
        print(f"Loading dataset: {self.dataset_name}")

        # Get total rows
        info = self.get_info()
        if self.total_rows == 0:
            # Try to infer from first fetch
            sample = self.fetch_rows(0, 1)
            if sample:
                print("Could not determine total rows, will fetch sequentially")

        target_rows = min(max_rows, self.total_rows) if max_rows and self.total_rows else (max_rows or 50000)
        print(f"Target: {target_rows} rows")

        all_docs = []
        all_queries = []

        offset = 0
        batch_size = 100

        while offset < target_rows:
            rows = self.fetch_rows(offset, batch_size)
            if not rows:
                break

            for row_data in rows:
                row = row_data.get('row', row_data)

                # Create document from context + title
                doc = Document(
                    id=str(row.get('id', row.get('uit_id', ''))),
                    title=row.get('title', ''),
                    description='',
                    content=row.get('context', ''),
                    category='Wikipedia',
                    date=''
                )
                all_docs.append(doc)

                # Store question for later use
                if row.get('question'):
                    all_queries.append({
                        'id': row.get('uit_id', row.get('id', '')),
                        'question': row.get('question'),
                        'answers': row.get('answers', {}).get('text', []),
                        'is_impossible': row.get('is_impossible', False)
                    })

            offset += len(rows)
            print(f"Fetched {offset}/{target_rows} rows...")

            if len(rows) < batch_size:
                break

        self._rows_cache = all_queries

        print(f"Loaded {len(all_docs)} documents and {len(all_queries)} questions")
        return all_docs

    def get_queries(self) -> List[Dict]:
        """Get the loaded queries with answers."""
        return self._rows_cache


class VietnameseNewsScraper:
    """
    Scraper for Vietnamese news websites.
    Scrapes articles from VnExpress and other sources.
    """

    def __init__(self, max_articles: int = 1000):
        self.max_articles = max_articles
        self.session = None

    def _get_session(self):
        """Get requests session with headers."""
        if self.session is None:
            try:
                import requests
                self.session = requests.Session()
                self.session.headers.update({
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                })
            except ImportError:
                return None
        return self.session

    def scrape_vnexpress_category(self, category: str = 'cong-nghe', pages: int = 5) -> List[Document]:
        """
        Scrape articles from VnExpress category.

        Args:
            category: VnExpress category (e.g., 'cong-nghe', 'kinh-doanh', 'the-thao')
            pages: Number of pages to scrape

        Returns:
            List of Document objects
        """
        session = self._get_session()
        if not session:
            print("requests library required for scraping")
            return []

        docs = []
        base_url = f"https://vnexpress.net/{category}"

        for page in range(1, pages + 1):
            try:
                if page == 1:
                    url = base_url
                else:
                    url = f"{base_url}-p{page}"

                print(f"Scraping {url}...")
                response = session.get(url, timeout=10)
                response.raise_for_status()

                # Parse article links
                article_links = self._extract_article_links(response.text, base_url)

                # Extract content from each article
                for link in article_links[:10]:  # Limit per page
                    article = self._scrape_article(link)
                    if article:
                        docs.append(article)
                        if len(docs) >= self.max_articles:
                            return docs

                    time.sleep(0.5)  # Be respectful

                time.sleep(1)

            except Exception as e:
                print(f"Error scraping page {page}: {e}")
                continue

        print(f"Scraped {len(docs)} articles")
        return docs

    def _extract_article_links(self, html: str, base_url: str) -> List[str]:
        """Extract article links from category page."""
        links = []
        # VnExpress article link pattern
        pattern = r'href="(https://vnexpress\.net/[^"]+)"'
        matches = re.findall(pattern, html)

        seen = set()
        for link in matches:
            # Filter to actual article links (not category, author, etc)
            if '/category/' not in link and '/author/' not in link:
                if link not in seen and link.startswith('https://vnexpress.net/'):
                    seen.add(link)
                    links.append(link)

        return links

    def _scrape_article(self, url: str) -> Optional[Document]:
        """Scrape single article from URL."""
        session = self._get_session()
        if not session:
            return None

        try:
            response = session.get(url, timeout=10)
            response.raise_for_status()

            html = response.text

            # Extract title
            title = self._extract_title(html)

            # Extract category
            category = self._extract_category(html)

            # Extract date
            date = self._extract_date(html)

            # Extract content
            content = self._extract_content(html)
            description = self._extract_description(html)

            if title and content:
                doc_id = url.split('/')[-1].split('-')[0] if '/' in url else url
                return Document(
                    id=doc_id,
                    title=title,
                    description=description,
                    content=content,
                    category=category,
                    date=date
                )

        except Exception as e:
            print(f"Error scraping article {url}: {e}")

        return None

    def _extract_title(self, html: str) -> str:
        """Extract article title."""
        # Try meta tag first
        match = re.search(r'<meta property="og:title" content="([^"]+)"', html)
        if match:
            return self._clean_html(match.group(1))

        # Try h1
        match = re.search(r'<h1[^>]*class="[^"]*title[^"]*"[^>]*>([^<]+)<', html)
        if match:
            return self._clean_html(match.group(1))

        return ""

    def _extract_category(self, html: str) -> str:
        """Extract article category."""
        match = re.search(r'<meta property="og:article:section" content="([^"]+)"', html)
        if match:
            return self._clean_html(match.group(1))
        return "unknown"

    def _extract_date(self, html: str) -> str:
        """Extract article date."""
        patterns = [
            r'<meta property="article:published_time" content="([^"]+)"',
            r'<meta name="publishdate" content="([^"]+)"',
            r'"datePublished":\s*"([^"]+)"',
        ]
        for pattern in patterns:
            match = re.search(pattern, html)
            if match:
                return match.group(1)[:10]  # Just date part
        return ""

    def _extract_description(self, html: str) -> str:
        """Extract article description/lead."""
        match = re.search(r'<meta property="og:description" content="([^"]+)"', html)
        if match:
            return self._clean_html(match.group(1))
        return ""

    def _extract_content(self, html: str) -> str:
        """Extract article content body."""
        # Try to find article body
        patterns = [
            r'<article[^>]*class="[^"]*fck[^"]*"[^>]*>(.*?)</article>',
            r'<div[^>]*class="[^"]*content[^"]*"[^>]*>(.*?)</div>',
        ]

        for pattern in patterns:
            match = re.search(pattern, html, re.DOTALL)
            if match:
                content = match.group(1)
                # Remove scripts and styles
                content = re.sub(r'<script[^>]*>.*?</script>', '', content, flags=re.DOTALL)
                content = re.sub(r'<style[^>]*>.*?</style>', '', content, flags=re.DOTALL)
                # Convert to plain text
                content = self._clean_html(content)
                # Clean up whitespace
                content = re.sub(r'\s+', ' ', content).strip()
                if len(content) > 100:
                    return content

        return ""

    def _clean_html(self, text: str) -> str:
        """Remove HTML tags and decode entities."""
        if not text:
            return ""
        # Remove tags
        text = re.sub(r'<[^>]+>', '', text)
        # Decode entities
        text = text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
        text = text.replace('&quot;', '"').replace('&#39;', "'").replace('&nbsp;', ' ')
        return text.strip()


@dataclass
class Document:
    """Represents a document in the IR system."""
    id: str
    title: str
    description: str
    content: str
    category: str
    date: str

    def __post_init__(self):
        # Ensure all fields are strings
        self.title = self.title or ""
        self.description = self.description or ""
        self.content = self.content or ""
        self.category = self.category or "unknown"
        self.date = self.date or ""

    def get_text(self) -> str:
        """Get full text content (title + description + content)."""
        return f"{self.title} {self.description} {self.content}"

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'title': self.title,
            'description': self.description,
            'content': self.content,
            'category': self.category,
            'date': self.date
        }


class DatasetLoader:
    """
    Dataset loader with auto-download, scraping, HuggingFace, and synthetic fallback.

    Supports:
    - Auto-download from public Vietnamese news datasets
    - Web scraping from VnExpress
    - HuggingFace datasets (UIT-ViQuAD2.0, etc.)
    - JSON format (VnNews-20k compatible)
    - CSV format
    - Synthetic generation for testing
    """

    # Known public Vietnamese news datasets
    DATASET_SOURCES = {
        'vietnamese-news': {
            'url': 'https://raw.githubusercontent.com/nguyenluong/Vietnamese-News-Dataset/main/vietnamese_news.json',
            'format': 'json',
            'description': 'Vietnamese News Dataset (GitHub)'
        },
        'vnExpress-samples': {
            'url': 'https://raw.githubusercontent.com/duyet/vnexpress-dataset/master/sample.json',
            'format': 'json',
            'description': 'VnExpress Sample Dataset'
        }
    }

    # HuggingFace datasets
    HF_DATASETS = {
        'uit-viquad2': 'taidng/UIT-ViQuAD2.0',
        'viquad': 'taidng/UIT-ViQuAD',
    }

    def __init__(self, data_path: Optional[str] = None):
        self.data_path = data_path
        self.documents: List[Document] = []
        self._downloaded_path: Optional[str] = None
        self.hf_queries: List[Dict] = []  # Store HF queries for evaluation

    def load(
        self,
        use_scraper: bool = True,
        target_docs: int = 20000,
        use_hf_dataset: str = None
    ) -> List[Document]:
        """
        Load documents with auto-download/scraping if needed.

        Args:
            use_scraper: If True, try scraping Vietnamese news sites
            target_docs: Target number of documents to collect
            use_hf_dataset: HuggingFace dataset name (e.g., 'uit-viquad2', 'viquad')
                           If None, will try HF if other methods fail

        Returns:
            List of Document objects
        """
        # If path specified, try to load from there
        if self.data_path:
            if self.data_path.endswith('.json'):
                return self._load_json()
            elif self.data_path.endswith('.csv'):
                return self._load_csv()

        all_docs = []

        # Try HuggingFace dataset first if specified
        if use_hf_dataset or (self.data_path and self.data_path.startswith('hf:')):
            hf_name = use_hf_dataset or self.data_path[3:]  # Remove 'hf:' prefix
            hf_docs = self._try_huggingface(hf_name, target_docs)
            if hf_docs:
                all_docs.extend(hf_docs)
                print(f"Loaded {len(hf_docs)} documents from HuggingFace")

        # Try auto-download first
        if len(all_docs) < target_docs:
            downloaded_docs = self._try_auto_download()
            if downloaded_docs:
                all_docs.extend(downloaded_docs)
                print(f"Downloaded {len(downloaded_docs)} documents")

        # Try scraping if needed
        if len(all_docs) < target_docs and use_scraper:
            scraped = self._try_scrape(target_docs - len(all_docs))
            if scraped:
                all_docs.extend(scraped)
                print(f"Scraped {len(scraped)} documents")

        # Fill remaining with synthetic
        if len(all_docs) < target_docs:
            remaining = target_docs - len(all_docs)
            print(f"Generating {remaining} synthetic documents to reach target...")
            synthetic = self._generate_synthetic(remaining)
            all_docs.extend(synthetic)

        self.documents = all_docs
        return all_docs

    def _try_huggingface(self, dataset_key: str, target_docs: int = 20000) -> Optional[List[Document]]:
        """Try to load from HuggingFace dataset."""
        if dataset_key not in self.HF_DATASETS:
            print(f"Unknown HuggingFace dataset: {dataset_key}")
            return None

        try:
            hf_dataset_name = self.HF_DATASETS[dataset_key]
            loader = HuggingFaceDatasetLoader(hf_dataset_name)
            docs = loader.load(max_rows=target_docs)
            self.hf_queries = loader.get_queries()  # Store queries for evaluation
            return docs
        except Exception as e:
            print(f"Failed to load from HuggingFace: {e}")
            return None

    def get_hf_queries(self) -> List[Dict]:
        """Get HuggingFace queries (questions with answers) for evaluation."""
        return self.hf_queries
        return all_docs

    def _try_scrape(self, target: int) -> Optional[List[Document]]:
        """Try to scrape Vietnamese news articles."""
        try:
            scraper = VietnameseNewsScraper(max_articles=target)

            # Scrape from multiple categories
            categories = ['cong-nghe', 'kinh-doanh', 'the-thao', 'suc-manh', 'giai-tri']
            all_articles = []
            articles_per_category = max(50, target // len(categories))

            for category in categories:
                if len(all_articles) >= target:
                    break

                print(f"Scraping category: {category}")
                articles = scraper.scrape_vnexpress_category(
                    category=category,
                    pages=3
                )
                all_articles.extend(articles)
                print(f"  Got {len(articles)} articles from {category}")

            if all_articles:
                return all_articles[:target]

        except Exception as e:
            print(f"Scraping failed: {e}")

        return None

    def _try_auto_download(self) -> Optional[List[Document]]:
        """Try to download Vietnamese news dataset from public sources."""
        try:
            import requests
        except ImportError:
            print("requests library not available, using synthetic data")
            return None

        # Get cache directory
        cache_dir = self._get_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)

        # Try each source
        for name, source in self.DATASET_SOURCES.items():
            try:
                print(f"Trying to download {source['description']}...")
                local_path = os.path.join(cache_dir, f"{name}.json")

                # Skip if already cached
                if os.path.exists(local_path):
                    print(f"Using cached data: {local_path}")
                    self._downloaded_path = local_path
                    return self._load_json_from_path(local_path)

                # Download with timeout
                response = requests.get(source['url'], timeout=30, stream=True)
                response.raise_for_status()

                # Check if it's compressed
                content_type = response.headers.get('content-type', '')

                if 'zip' in content_type or source['url'].endswith('.zip'):
                    # Handle zip file
                    zip_path = local_path.replace('.json', '.zip')
                    with open(zip_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    # Extract
                    with zipfile.ZipFile(zip_path, 'r') as z:
                        json_files = [f for f in z.namelist() if f.endswith('.json')]
                        if json_files:
                            z.extract(json_files[0], cache_dir)
                            local_path = os.path.join(cache_dir, json_files[0])
                elif 'tar' in content_type or source['url'].endswith(('.tar.gz', '.tgz')):
                    # Handle tar file
                    tar_path = local_path.replace('.json', '.tar.gz')
                    with open(tar_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    with tarfile.open(tar_path, 'r:gz') as t:
                        json_files = [f for f in t.getnames() if f.endswith('.json')]
                        if json_files:
                            t.extract(json_files[0], cache_dir)
                            local_path = os.path.join(cache_dir, json_files[0])
                else:
                    # Direct JSON
                    with open(local_path, 'w', encoding='utf-8') as f:
                        f.write(response.text)

                print(f"Downloaded to: {local_path}")
                self._downloaded_path = local_path
                return self._load_json_from_path(local_path)

            except Exception as e:
                print(f"Failed to download from {source['url']}: {e}")
                continue

        return None

    def _get_cache_dir(self) -> str:
        """Get cache directory for downloaded datasets."""
        home = os.path.expanduser('~')
        cache_dir = os.path.join(home, '.cache', 'viretrieve')
        return cache_dir

    def _load_json_from_path(self, path: str) -> List[Document]:
        """Load JSON from specific path."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            docs = []
            # Handle different JSON formats
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                # Try common keys
                items = data.get('articles', data.get('data', data.get('news', [data])))
                if isinstance(items, dict):
                    items = list(items.values())

            for item in items:
                if not isinstance(item, dict):
                    continue

                doc = Document(
                    id=str(item.get('id', item.get('_id', item.get('link', '')))),
                    title=self._extract_field(item, ['title', 'headline', 'subject']),
                    description=self._extract_field(item, ['description', 'summary', 'snippet', 'lead']),
                    content=self._extract_field(item, ['content', 'body', 'text', 'article']),
                    category=self._extract_field(item, ['category', 'topic', 'type', 'group']),
                    date=self._extract_field(item, ['date', 'published', 'time', 'created_at', 'pub_date'])
                )
                docs.append(doc)

            if docs:
                print(f"Loaded {len(docs)} documents from {path}")
                self.documents = docs
                return docs

        except Exception as e:
            print(f"Error loading JSON from {path}: {e}")

        return None

    def _extract_field(self, item: dict, keys: List[str]) -> str:
        """Extract first matching field from dict."""
        for key in keys:
            val = item.get(key)
            if val:
                if isinstance(val, str):
                    return val
                elif isinstance(val, (int, float)):
                    return str(val)
                elif isinstance(val, dict):
                    # Try nested keys
                    for nested_key in ['text', 'content', 'rendered']:
                        nested = val.get(nested_key)
                        if nested:
                            return str(nested)
        return ""

    def _load_json(self) -> List[Document]:
        """Load from JSON file (VnNews-20k format)."""
        if not self.data_path:
            return []

        result = self._load_json_from_path(self.data_path)
        if result:
            return result

        # Fallback to manual parsing
        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        docs = []
        for item in data:
            doc = Document(
                id=str(item.get('id', item.get('_id', ''))),
                title=item.get('title', ''),
                description=item.get('description', item.get('summary', '')),
                content=item.get('content', ''),
                category=item.get('category', item.get('topic', 'unknown')),
                date=item.get('date', item.get('published_date', ''))
            )
            docs.append(doc)
        self.documents = docs
        return docs

    def _load_csv(self) -> List[Document]:
        """Load from CSV file."""
        import csv
        docs = []
        with open(self.data_path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                doc = Document(
                    id=row.get('id', row.get('_id', '')),
                    title=row.get('title', ''),
                    description=row.get('description', row.get('summary', '')),
                    content=row.get('content', ''),
                    category=row.get('category', row.get('topic', 'unknown')),
                    date=row.get('date', row.get('published_date', ''))
                )
                docs.append(doc)
        self.documents = docs
        return docs

    def _generate_synthetic(self, n_docs: int = 20000) -> List[Document]:
        """
        Generate synthetic Vietnamese news documents for testing.

        Topics: technology, economy, sports, health, entertainment
        """
        random.seed(42)

        topics = {
            'Công nghệ': {
                'keywords': ['công nghệ', 'AI', 'trí tuệ nhân tạo', 'máy tính', 'điện thoại',
                            'iPhone', 'Samsung', 'smartphone', 'lập trình', 'software', 'hardware',
                            'startup', 'fintech', 'blockchain', 'crypto', 'robot', 'tự động'],
                'titles': [
                    "{keyword} {action} {product}",
                    "{keyword} {action} {company} {detail}",
                    "{keyword} {action} {year} có gì mới?",
                    "{company} {action} {keyword} {detail}",
                ]
            },
            'Kinh tế': {
                'keywords': ['kinh tế', 'thị trường', 'chứng khoán', 'vàng', 'USD', 'tỷ giá',
                            'xăng dầu', 'lãi suất', 'ngân hàng', 'bất động sản', 'bán lẻ'],
                'titles': [
                    "{keyword} {action} {detail}",
                    "{keyword} {year}: {trend} {metric}",
                    "{metric} {keyword} {action} {time}",
                    "{action} {keyword} {detail}",
                ]
            },
            'Thể thao': {
                'keywords': ['bóng đá', 'tennis', 'cầu lông', 'bơi lội', 'olympic', 'vietnam',
                            'world cup', ' AFF Cup', ' Champions League', 'NBA'],
                'titles': [
                    "{keyword} {action} {tournament}",
                    "{team} {action} {keyword} {result}",
                    "{keyword} {year}: {summary}",
                ]
            },
            'Sức khỏe': {
                'keywords': ['vaccine', 'covid', 'bệnh', 'thuốc', 'điều trị', 'phòng bệnh',
                            'dinh dưỡng', 'ung thư', 'tim mạch', 'tiểu đường'],
                'titles': [
                    "{keyword} {action} {disease}",
                    "{expert} {action} về {keyword}",
                    "{keyword} {year}: {advice}",
                ]
            },
            'Giải trí': {
                'keywords': ['phim', 'ca nhạc', 'ca sĩ', 'diễn viên', 'idol', 'kpop', 'hollywood',
                            'netflix', 'game', 'esports', 'streamer'],
                'titles': [
                    "{keyword} {action} {person}",
                    "{person} {action} {keyword}",
                    "{keyword} {year}: {event}",
                ]
            }
        }

        actions = ['ra mắt', 'phát triển', 'ứng dụng', 'triển khai', 'cập nhật', 'mua', 'bán',
                   'tăng', 'giảm', 'đạt', 'dự đoán', 'phân tích', 'đánh giá', 'so sánh']
        companies = ['Apple', 'Google', 'Microsoft', 'Meta', 'Tesla', 'Samsung', 'Viettel',
                    'VNPT', 'FPT', 'Vingroup', 'Momo', 'Shopee', 'Lazada']
        metrics = ['Giá', 'Doanh thu', 'Lợi nhuận', 'Vốn hóa', 'Kim ngạch']
        trends = ['tăng trưởng', 'sụt giảm', 'ổn định', 'biến động']
        times = ['hôm nay', 'tuần này', 'tháng này', 'quý này', 'năm nay']

        docs = []
        for i in range(n_docs):
            topic = random.choice(list(topics.keys()))
            topic_data = topics[topic]
            keyword = random.choice(topic_data['keywords'])
            template = random.choice(topic_data['titles'])

            title = template.format(
                keyword=keyword,
                action=random.choice(actions),
                company=random.choice(companies),
                product=random.choice(['mới', 'công nghệ', 'sản phẩm']),
                detail=random.choice(['chi tiết', 'toàn diện', 'hot', 'nóng']),
                year=random.choice(['2024', '2025', '2026']),
                metric=random.choice(metrics),
                trend=random.choice(trends),
                time=random.choice(times),
                team=random.choice(['ĐT Việt Nam', 'Man United', 'Real Madrid', 'Man City']),
                tournament=random.choice(['World Cup', 'AFF Cup', 'Euro']),
                result=random.choice(['thắng', 'thua', 'hòa']),
                expert=random.choice(['Bác sĩ', 'Chuyên gia', 'Giáo sư']),
                disease=random.choice(['ung thư', 'tiểu đường', 'tim mạch']),
                advice=random.choice(['cần biết', 'lưu ý', 'quan trọng']),
                person=random.choice(['Sơn Tùng', 'Singer A', 'Actor B']),
                event=random.choice(['đáng chú ý', 'hot nhất', 'nổi bật']),
            )

            # Generate content
            sentences = [
                f"{title}.",
                f" Theo thông tin được công bố, {keyword} đang là chủ đề được quan tâm nhiều nhất.",
                f"Nhiều chuyên gia nhận định rằng {keyword} sẽ tiếp tục phát triển trong thời gian tới.",
                f"Các số liệu cho thấy {random.choice(metrics).lower()} liên quan đến {keyword} đã có những biến động {random.choice(trends)}.",
                f"Người tiêu dùng đặc biệt quan tâm đến {keyword} {random.choice(times)}.",
                f"Doanh nghiệp trong ngành {topic.lower()} đang tích cực ứng dụng {keyword} vào sản xuất.",
                f"Dự báo từ các chuyên gia cho thấy xu hướng {random.choice(trends)} của {keyword} sẽ tiếp tục.",
                f"Các nhà đầu tư đang theo dõi sát sao diễn biến của {keyword} {random.choice(times)}.",
            ]
            random.shuffle(sentences)
            content = " ".join(sentences[:5])

            description = f"Tin tức về {keyword} trong lĩnh vực {topic.lower()}."

            doc = Document(
                id=f"doc_{i+1:05d}",
                title=title,
                description=description,
                content=content,
                category=topic,
                date=f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
            )
            docs.append(doc)

        self.documents = docs
        return docs


# Sample queries for evaluation (100 queries)
SAMPLE_QUERIES = [
    # Technology
    "trí tuệ nhân tạo", "AI và machine learning", "iPhone mới ra mắt",
    "Samsung smartphone", "công nghệ 5G", "ứng dụng fintech",
    "startup công nghệ", "blockchain Việt Nam", "lập trình Python",
    "robot tự động", "máy học deep learning", "an ninh mạng",
    "điện toán đám mây", "IoT Internet of Things", "thực tế ảo VR",
    "thực tế tăng cường AR", "dữ liệu lớn big data", "phần mềm mã nguồn mở",

    # Economy
    "giá vàng hôm nay", "tỷ giá USD", "chứng khoán Việt Nam",
    "lãi suất ngân hàng", "thị trường bất động sản", "giá xăng dầu",
    "xuất khẩu Việt Nam", "nhập khẩu Trung Quốc", "doanh nghiệp Việt",
    "kinh tế số", "thương mại điện tử", "Shopee Lazada",
    "vốn đầu tư nước ngoài", "GDP Việt Nam", "lạm phát",
    "ngân hàng số", "ví điện tử", "thanh toán di động",

    # Sports
    "ĐT Việt Nam AFF Cup", "World Cup 2026", "Champions League",
    "tennis Vietnamese", "bơi lội Olympic", "cầu lông thế giới",
    "bóng đá Việt Nam", "Manchester United", "Real Madrid",
    "Cristiano Ronaldo", "Lionel Messi", "NBA playoffs",
    "eSports Việt Nam", " game online", "liên minh huyền thoại",

    # Health
    "vaccine Covid", "phòng chống ung thư", "điều trị tiểu đường",
    "sức khỏe tim mạch", "dinh dưỡng cân bằng", "vitamin cho trẻ",
    "bệnh viêm đường hô hấp", "thuốc men giá rẻ", "bảo hiểm y tế",
    "y tế cơ sở", "bệnh viện tư nhân", "khám chữa bệnh",

    # Scams/Fraud
    "lừa đảo chuyển khoản", "lừa đảo online", "mua hàng giả",
    "web lừa đảo", "tội phạm mạng", "bảo mật tài khoản",
    "đa cấp trái phép", "lừa đảo đầu tư", "bitcoin lừa đảo",

    # Entertainment
    "phim mới Netflix", "ca sĩ Sơn Tùng", "diễn viên Việt Nam",
    "nhạc rap Việt", "Kpop hot", "hollywood gossip",
    "game mobile", "phim hoạt hình", "sách mới phát hành",

    # More diverse
    "du lịch Việt Nam", "ẩm thực Hà Nội", "món ngon miền Nam",
    "nông nghiệp công nghệ", "biến đổi khí hậu", "ô nhiễm môi trường",
    "giáo dục đại học", "thi cử THPT", "du học Mỹ",
    "hộ chiếu vaccine", "chính sách mới", "luật giao thông",
]


def get_sample_queries(n: int = 100) -> list:
    """Get n sample queries for evaluation."""
    if n <= len(SAMPLE_QUERIES):
        return SAMPLE_QUERIES[:n]
    # Pad with variations
    base = SAMPLE_QUERIES.copy()
    while len(base) < n:
        for q in SAMPLE_QUERIES:
            if len(base) >= n:
                break
            base.append(q + " " + random.choice(["mới nhất", "hot", "2024", "cập nhật"]))
    return base[:n]
