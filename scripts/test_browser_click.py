import asyncio
from playwright.async_api import async_playwright

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        console_logs = []
        page_errors = []
        page.on("console", lambda msg: console_logs.append(f"[{msg.type}] {msg.text}"))
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        await page.goto("http://localhost:8000/mobile")
        await asyncio.sleep(1.5)

        # Page errors check
        if page_errors:
            print("PAGE ERRORS:", page_errors)
        else:
            print("No page errors - Clean load!")

        # Simulate full tap flow: dispatch a real PointerEvent on the canvas
        result = await page.evaluate("""() => {
            const canvas = document.getElementById('arCanvas');
            const rect = canvas.getBoundingClientRect();
            const cx = rect.left + rect.width / 2;
            const cy = rect.top + rect.height / 2;

            // Dispatch a real pointerdown event on the canvas
            const event = new PointerEvent('pointerdown', {
                bubbles: true,
                cancelable: true,
                clientX: cx,
                clientY: cy,
                pointerId: 1,
                pointerType: 'touch',
            });
            canvas.dispatchEvent(event);

            return { dispatched: true, cx, cy };
        }""")
        print("Dispatched event:", result)

        await asyncio.sleep(0.5)

        # Check state
        state = await page.evaluate("""() => {
            return {
                isTracking: isTracking,
                activeBoxLocked: activeBox.isLocked,
                corners: activeBox.corners ? activeBox.corners.length : 0,
                currentMode: currentMode,
                liveText: document.getElementById('liveText').textContent,
                distVal: document.getElementById('distVal').textContent,
                tapLogs: window._tapLogs || []
            };
        }""")
        print("State after dispatch:", state)

        # Check console
        print("\nConsole logs:", [l for l in console_logs if 'Tap' in l or 'Track' in l or 'Error' in l or 'error' in l.lower()])

        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())
