import requests, re
from bs4 import BeautifulSoup

r = requests.get('https://aiforthai.in.th/corpus.php', timeout=15,
                 headers={'User-Agent': 'Mozilla/5.0'})
print("Status:", r.status_code)

urls = re.findall(r'https?://[^\s"\'<>]+', r.text)
for u in urls:
    if any(x in u.lower() for x in ['lst', 'corpus', 'download', 'tar', 'zip']):
        print("URL:", u)

soup = BeautifulSoup(r.text, 'html.parser')
print("\n--- All links ---")
for a in soup.find_all('a', href=True):
    href = a['href']
    text = a.text.strip()
    print(href, "|", text[:60])
