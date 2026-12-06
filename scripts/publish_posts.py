"""Публикует посты из posts/queue/*.json в блог wearetech.ru через API Webasyst.

Формат файла поста (UTF-8):
{
  "title": "Заголовок",
  "url": "slug-posta",                     # адрес /blog/<url>/
  "text": "<h1>...</h1>...",               # HTML текста
  "meta_title": "... | WeAreTech",
  "meta_description": "...",
  "meta_keywords": "...",
  "cover": "covers/slug-posta.png",        # обложка 1600x900 в репозитории, необязательно
  "status": "draft"                        # необязательно: сохранить черновиком, не публиковать
}
После публикации файл переносится в posts/published/, туда же дописываются id поста и адрес обложки;
адрес обложки добавляется в covers.json (по нему тема подставляет картинку в карточку поста).
Ключ API берётся из секрета WA_TOKEN (scope: blog,photos).
"""
import glob, json, os, sys, shutil
import requests

SITE = 'https://wearetech.ru'
TOKEN = os.environ.get('WA_TOKEN', '').strip()
BLOG_ID = int(os.environ.get('WA_BLOG_ID', '1'))


def api(method, data=None, files=None, params=None):
    # хостинг отрезает заголовок Authorization, поэтому ключ передаём полем POST-запроса
    r = requests.post(SITE + '/api.php/' + method, params=dict(params or {}, format='json'),
                      data=dict(data or {}, access_token=TOKEN), files=files, timeout=120)
    try:
        j = r.json()
    except ValueError:
        raise RuntimeError('%s: HTTP %s %s' % (method, r.status_code, r.text[:300]))
    if isinstance(j, dict) and j.get('error'):
        raise RuntimeError('%s: %s %s' % (method, j.get('error'), j.get('error_description', '')))
    return j


def photo_url(info):
    for k in ('url_crop', 'image_url', 'url', 'thumb_big', 'thumb'):
        v = info.get(k) if isinstance(info, dict) else None
        if isinstance(v, str) and '/wa-data/' in v:
            v = v if v.startswith('http') else SITE + v
            return v
    pid = int(info['id'])
    ext = info.get('ext', 'png')
    return '%s/wa-data/public/photos/%02d/%02d/%d/%d.970.%s' % (SITE, pid % 100, (pid // 100) % 100, pid, pid, ext)


def main():
    files = sorted(glob.glob('posts/queue/*.json'))
    if not files:
        print('Очередь пуста'); return
    if not TOKEN:
        print('Нет секрета WA_TOKEN'); sys.exit(1)
    covers = json.load(open('covers.json', encoding='utf-8')) if os.path.exists('covers.json') else {}
    failed = 0
    for path in files:
        p = json.load(open(path, encoding='utf-8'))
        print('==', path, p.get('title'))
        try:
            def save_progress():  # чтобы при повторном запуске не создать пост и обложку второй раз
                json.dump(p, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            cover = p.get('cover_url')
            if not cover and p.get('cover') and os.path.exists(p['cover']):
                with open(p['cover'], 'rb') as fh:
                    info = api('photos.photo.add', data={'status': 1, 'name': p['title']},
                               files={'file': (os.path.basename(p['cover']), fh, 'image/png')})
                cover = photo_url(info)
                p['cover_url'] = cover
                save_progress()
                print('обложка:', cover)
            pid = p.get('post_id')
            if not pid:
                post = api('blog.post.add', data={'blog_id': BLOG_ID, 'title': p['title']})
                pid = post['id']
                p['post_id'] = pid
                save_progress()
            upd = {k: p[k] for k in ('title', 'text', 'url', 'meta_title', 'meta_description', 'meta_keywords') if p.get(k)}
            if p.get('status') == 'draft':  # тестовый или отложенный пост: оставить черновиком
                upd['status'] = 'draft'
            try:
                post = api('blog.post.update', data=upd, params={'id': pid})
            except RuntimeError as e:
                # после сохранения метод перечитывает пост поиском, который не видит черновики: данные уже записаны
                if 'Post not found' not in str(e) or p.get('status') != 'draft':
                    raise
                post = {}
            url = post.get('url') or p.get('url')
            print('опубликован id=%s url=%s' % (pid, url))
            p['post_url'] = '%s/blog/%s/' % (SITE, url)
            if cover:
                p['cover_url'] = cover
                covers[url] = cover
            json.dump(p, open('posts/published/' + os.path.basename(path), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.remove(path)
        except Exception as e:  # оставляем пост в очереди, чтобы повторить
            failed += 1
            print('ОШИБКА:', e)
    json.dump(covers, open('covers.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
