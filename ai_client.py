import os
from dotenv import load_dotenv
from typing import Dict, Any, Optional
from openai import OpenAI
from openai import RateLimitError, APIError


class AIClient:
    """AI客户端类，使用OpenAI SDK封装API调用逻辑"""
    
    def __init__(self):
        """
        初始化AI客户端，加载环境配置
        """
        # 加载.env文件
        load_dotenv()
        
        # 读取环境变量
        self.model = os.getenv("AGENT_MODEL", "gpt-3.5-turbo")  # 默认使用gpt-3.5-turbo
        self.api_key = os.getenv("AGENT_API_KEY")
        self.api_base_url = os.getenv("AGENT_API_BASE_URL")
        
        # 验证配置
        self._validate_config()
        
        # 创建OpenAI客户端
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base_url if self.api_base_url else None
        )
    
    def _validate_config(self):
        """验证配置是否完整"""
        if not self.api_key:
            raise ValueError("AGENT_API_KEY环境变量未设置")
    
    def generate_response(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2000, max_retries: int = 3) -> Optional[str]:
        """
        生成AI响应，支持重试机制
        
        Args:
            prompt: 提示词
            temperature: 温度参数，控制生成的随机性
            max_tokens: 最大生成token数
            max_retries: 最大重试次数
            
        Returns:
            AI生成的响应文本，失败则返回None
        """
        import time
        
        for attempt in range(max_retries):
            try:
                # 使用OpenAI SDK调用
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                # 提取生成的内容
                if response.choices and len(response.choices) > 0:
                    return response.choices[0].message.content
                else:
                    print(f"AI响应格式错误")
                    return None
                    
            except RateLimitError as e:
                print(f"API速率限制 (尝试 {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # 指数退避
                    print(f"{wait_time}秒后重试...")
                    time.sleep(wait_time)
                else:
                    return None
            except APIError as e:
                print(f"API请求失败 (尝试 {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"{wait_time}秒后重试...")
                    time.sleep(wait_time)
                else:
                    return None
            except Exception as e:
                print(f"未知错误: {e}")
                return None
    
    def test_connection(self) -> bool:
        """
        测试AI连接是否正常
        
        Returns:
            连接正常返回True，否则返回False
        """
        try:
            test_prompt = "你好，测试连接"
            response = self.generate_response(test_prompt, max_tokens=50)
            return response is not None
        except Exception as e:
            print(f"连接测试失败: {e}")
            return False


if __name__ == "__main__":
    # 测试AI客户端
    print("=== 测试AI客户端 ===")
    
    try:
        client = AIClient()
        print("AI客户端初始化成功")
        
        # 测试连接
        if client.test_connection():
            print("AI连接测试成功")
        else:
            print("AI连接测试失败")
            
        # 测试生成响应
        test_prompt = "请计算1+1等于多少"
        response = client.generate_response(test_prompt)
        print(f"测试响应: {response}")
        
    except Exception as e:
        print(f"测试失败: {e}")