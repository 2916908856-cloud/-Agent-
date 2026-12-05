from playwright.sync_api import Page, expect

def test_ui_page_load(page: Page):
    """测试前端页面能否加载"""
    page.goto("http://127.0.0.1:8000/")
    expect(page.locator("h1")).to_contain_text("多 Agent 临床辅助决策系统")

def test_ui_fill_sample(page: Page):
    """测试填入示例病例功能"""
    page.goto("http://127.0.0.1:8000/")
    page.click("text=填入示例病例")
    textarea = page.locator("textarea")
    expect(textarea).not_to_be_empty()

def test_ui_analyze_btn_disabled_on_empty(page: Page):
    """测试空输入时按钮是否禁用"""
    page.goto("http://127.0.0.1:8000/")
    btn = page.locator("button", has_text="开始分析")
    expect(btn).to_be_disabled()