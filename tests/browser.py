"""End-to-end regression checks for the live demo, using real Chrome pointer events."""
import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw
from benchmark import browser, sync_playwright

# Independent drawings in pad coordinates, with no training samples or fonts.
STROKES = {
    '0': [[(122,38),(78,48),(56,96),(53,146),(75,187),(120,202),(164,183),(182,133),(176,79),(154,46),(122,38)]],
    '1': [[(82,79),(123,40),(121,197)]],
    '2': [[(48,78),(72,46),(108,34),(155,43),(171,76),(158,107),(54,199),(186,193)]],
    '3': [[(54,62),(91,38),(143,37),(170,64),(166,90),(112,117),(154,120),(182,145),(165,185),(131,201),(89,195),(57,173)]],
    '4': [[(71,38),(42,144),(190,141)],[(146,51),(146,205)]],
    '5': [[(177,43),(69,42),(57,114),(125,99),(159,108),(182,141),(163,186),(119,201),(65,184)]],
    '6': [[(153,31),(105,58),(66,108),(59,161),(92,201),(144,200),(173,173),(168,134),(135,112),(96,118),(62,152)]],
    '7': [[(45,44),(187,42),(95,206)]],
    '8': [[(119,111),(71,84),(70,53),(115,32),(156,40),(168,72),(119,111),(65,148),(63,179),(93,199),(142,198),(178,172),(164,139),(119,111)]],
    '9': [[(173,84),(150,42),(108,36),(68,56),(63,99),(99,125),(151,116),(171,85),(163,204)]],
    'A': [[(43,199),(114,38),(193,204)],[(71,142),(161,139)]],
    'B': [[(65,200),(62,40),(135,41),(167,69),(157,102),(71,117),(149,119),(182,148),(160,188),(66,201)]],
    'L': [[(69,40),(63,191),(177,191)]],
    'T': [[(44,46),(192,41)],[(117,42),(119,194)]],
    'Z': [[(47,48),(188,43),(51,192),(189,189)]],
    '+': [[(46,119),(187,122)],[(123,37),(118,204)]],
    '−': [[(36,121),(119,120),(202,114)]],
    '×': [[(56,42),(192,192)],[(184,45),(55,198)]],
    '÷': [[(37,112),(191,116)],[(112,60)],[(117,175)]],
    '=': [[(36,86),(186,82)],[(46,143),(192,146)]],
    '<': [[(173,34),(59,109),(163,196)]],
    '>': [[(58,45),(168,116),(58,188)]],
}


def draw(page, ch):
    page.locator('#m0-btn-clear').click()
    pad = page.locator('#m0-draw-canvas')
    pad.scroll_into_view_if_needed()
    b = pad.bounding_box()
    for points in STROKES[ch]:
        for i, (x,y) in enumerate(points):
            page.mouse.move(b['x'] + x*b['width']/240, b['y'] + y*b['height']/240)
            if not i:
                page.mouse.down()
        page.mouse.up()
    page.wait_for_function('!LAB.m0.empty')
    return page.locator('#m0-pred-top').inner_text()


def run(page):
    def mode(key):
        page.locator('[data-m0-set="'+key+'"]').click()

    for key, labels in [('auto',STROKES), ('digits','0123456789'), ('letters','ABLTZ'), ('math','+−×÷=<>')]:
        mode(key)
        actual = {ch: draw(page,ch) for ch in labels}
        print(key, actual, flush=True)
        for expected, result in actual.items():
            # Auto explicitly lists visually ambiguous aliases. Specialized
            # modes should rank the intended class first for these strokes.
            assert (expected in result if key == 'auto' else result.startswith(expected)), (expected, result)
    page.locator('#m0-btn-undo').click()
    assert page.evaluate('LAB.m0.empty')
    assert page.locator('#m0-probs').inner_text() == ''
    mode('auto')
    page.locator('#m0-draw-canvas').click()
    assert page.evaluate('LAB.m0.shortMark && LAB.m0.empty')
    misses = page.evaluate("""() => {
      const misses=[];
      for (const ch of '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+−×÷=<>') {
        m0TypeCharacter(ch);
        const result = document.getElementById('m0-pred-top').textContent;
        if (result !== ch) misses.push([ch,result]);
      }
      return misses;
    }""")
    assert not misses, misses
    page.locator('#m0-type-input').fill('@')
    assert page.evaluate("LAB.m0.empty && !LAB.m0.trueLabel && LAB.m0.setKey === 'auto'")
    for bg, fg in [('white','black'),('black','white'),((0,0,0,0),'black')]:
        image = Image.new('RGBA',(320,240),bg)
        pen = ImageDraw.Draw(image)
        pen.line([(41,105),(170,105)],fill=fg,width=14)
        pen.line([(104,39),(104,164)],fill=fg,width=14)
        data = io.BytesIO()
        image.save(data,format='PNG')
        prev = page.evaluate('LAB.m0.inputVersion')
        page.set_input_files('#m0-file',dict(name='plus.png', mimeType='image/png', buffer=data.getvalue()))
        page.wait_for_function("v => LAB.m0.inputVersion >= v + 2 && LAB.m0.source === 'upload'",arg=prev)
        assert page.locator('#m0-pred-top').inner_text() == '+'
    mode('math')
    assert draw(page,'+') == '+'
    page.locator('#m0-btn-undo').click()
    assert page.locator('#m0-pred-top').inner_text() == '−'
    page.locator('#m0-margin summary').click()
    assert 'percentage points' in page.locator('#m0-margin-calc').inner_text()
    assert page.evaluate('Math.abs(LAB.m0.ws.probs.reduce((a,b)=>a+b,0)-1) < 1e-5')
    mode('digits')
    assert draw(page,'7') == '7'
    page.locator('#m0-experiment summary').click()
    page.locator('#m0-btn-retrain').click()
    page.wait_for_function('LAB.m0.fontMode && LAB.m0.ready && !LAB.m0.training', timeout=90000)
    assert page.evaluate('LAB.m0.testAcc > .65 && LAB.m0.epoch === 22')
    page.locator('#m0-restore').click()
    assert page.locator('#m0-pred-top').inner_text() == '7'
    page.evaluate("m0StartTraining('digits'); m0UseModel('math')")
    page.wait_for_timeout(80)
    assert page.evaluate("!LAB.m0.training && LAB.m0.net.K===7")
    for i in range(10):
        page.locator('#m0-stages button').nth(i).click()
        assert page.evaluate('LAB.m0.stage') == i
    page.set_viewport_size({'width': 390, 'height': 850})
    mode('math')
    assert draw(page, '+') == '+'
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    for i in [1,2,3,4,5,6,7,8,9,0]:
        page.evaluate('i => switchModule(i)',i)
        if i in [5,9]:
            page.wait_for_timeout(200)
        assert page.locator('#view-mod-'+str(i)).is_visible()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default=Path('index.html').resolve().as_uri())
    args = parser.parse_args()
    with sync_playwright() as p:
        b = browser(p)
        page = b.new_page(viewport={'width':1440,'height':1024})
        errors = []
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.goto(args.url)
        run(page)
        assert not errors, errors
        b.close()
        print('Passed')
