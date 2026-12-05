import json
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from src.config.settings import get_settings

settings = get_settings()
print(f"Model: {settings.openai_model}, Key: {settings.openai_api_key[:8] if settings.openai_api_key else None}, Base: {settings.openai_base_url}")
def generate_ai_test_cases():
    settings = get_settings()
    # 使用你项目里现成的 DeepSeek 配置
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.8,  # 温度调高，让 AI 发散思维，生成各种奇葩数据
    )

    # 核心 Prompt：让 AI 扮演测试专家
    prompt = """你是一位资深医疗测试专家。请为“临床辅助决策系统”生成 5 个具有挑战性的患者输入描述。
    要求：
    1. 包含 1 个正常病例（如普通感冒/肺炎）。
    2. 包含 1 个极端病例（如百岁老人、孕妇）。
    3. 包含 1 个信息缺失的病例（如只写了“头痛”，没写年龄、性别）。
    4. 包含 1 个多病并发、用药复杂的病例。
    5. 包含 1 个极长文本描述。

    请严格只返回一个 JSON 数组，不要任何 markdown 标记。格式如下：
    [
      {"id": "ai_case_1", "desc": "患者描述文本..."},
      {"id": "ai_case_2", "desc": "患者描述文本..."}
    ]
    """

    try:
        print("🤖 正在呼叫 AI 生成新的测试数据...")
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content.strip()

        # 清洗可能带上的 markdown 标记
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]

        cases = json.loads(content.strip())

        # 保存为 JSON 文件，供 Pytest 读取
        file_path = "test_cases/ai_generated_cases.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(cases, f, ensure_ascii=False, indent=2)

        print(f"✅ 成功生成 {len(cases)} 条 AI 测试用例，已保存至 {file_path}")
        return cases
    except Exception as e:
        print(f"❌ AI 生成失败: {e}")
        return []


if __name__ == "__main__":
    generate_ai_test_cases()
