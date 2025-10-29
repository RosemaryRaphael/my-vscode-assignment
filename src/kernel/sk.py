import os
import sys
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.contents import ChatHistory
from plugins.leavemanagement import LeaveManagementPlugin
from plugins.kb import KBPlugin

load_dotenv()


class HRAssistant:
    """HR Assistant using Semantic Kernel with Azure OpenAI"""
    
    def __init__(self, pdf_path: str):
        """
        Initialize the HR Assistant with Azure OpenAI and plugins.
        
        Args:
            pdf_path: Path to the HR policy PDF file
        """
        self.kernel = Kernel()
        
        service_id = "azure_chat"
        self.chat_service = AzureChatCompletion(
            service_id=service_id,
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
            endpoint=os.getenv("AZURE_OPENAI_API_BASE"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
        )
        self.kernel.add_service(self.chat_service)
        
        print("Initializing plugins...")
        
        self.kb_plugin = KBPlugin(pdf_path=pdf_path)
        self.kernel.add_plugin(self.kb_plugin, plugin_name="KBPlugin")
        
        self.leave_plugin = LeaveManagementPlugin()
        self.kernel.add_plugin(self.leave_plugin, plugin_name="LeaveManagementPlugin")
        
        print("Plugins initialized successfully!\n")
        
        self.chat_history = ChatHistory()
        self.chat_history.add_system_message(
            """You are a helpful HR assistant that helps employees with:
1. Leave management (applying, canceling, checking balance)
2. Answering questions about HR policies, benefits and procedures from the knowledge base

When users ask about policies or benefits, search the knowledge base.
When users want to manage leave, use the leave management functions.
Always be professional, clear, and helpful in your responses.

For leave operations, you need:
- Employee ID (e.g., emp1, emp2, emp3)
- Leave type (Sick Leave, Casual Leave, Maternity Leave, or Unpaid Leave)
- Number of days (for apply/cancel operations)

If any required information is missing, politely ask the user for it."""
        )
        
        self.execution_settings = self.kernel.get_prompt_execution_settings_from_service_id(service_id)
        self.execution_settings.function_choice_behavior = FunctionChoiceBehavior.Auto(
            filters={"included_plugins": ["KBPlugin", "LeaveManagementPlugin"]}
        )
    
    async def chat(self, user_message: str) -> str:
        """
        Process user message and return assistant response.
        
        Args:
            user_message: The user's input message
            
        Returns:
            The assistant's response
        """
        self.chat_history.add_user_message(user_message)
        
        try:
            response = await self.chat_service.get_chat_message_content(
                chat_history=self.chat_history,
                settings=self.execution_settings,
                kernel=self.kernel
            )
            
            self.chat_history.add_assistant_message(str(response))
            
            return str(response)
            
        except Exception as e:
            error_message = f"Error processing request: {str(e)}"
            print(f"Error: {e}")
            return error_message
    
    def reset_conversation(self):
        """Reset the chat history."""
        self.chat_history.clear()
        self.chat_history.add_system_message(
            """You are a helpful HR assistant that helps employees with:
1. Leave management (applying, canceling, checking balance)
2. Answering questions about HR policies, benefits, and procedures from the knowledge base

When users ask about policies or benefits, search the knowledge base.
When users want to manage leave, use the leave management functions.
Always be professional, clear, and helpful in your responses."""
        )
        print("Conversation reset.")


async def main():
    """Main function to run the HR Assistant."""
    
    PDF_PATH = "hr_policy.pdf"  
    
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found at {PDF_PATH}")
        print("Please update the PDF_PATH variable with the correct path to your HR policy PDF.")
        return

    assistant = HRAssistant(pdf_path=PDF_PATH)
    
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                print("\nBot: Exiting the chat.")
                break
            
            if user_input.lower() == 'reset':
                assistant.reset_conversation()
                continue
            
            if not user_input:
                continue
            
            print("\nAssistant: ", end="", flush=True)
            response = await assistant.chat(user_input)
            print(response)
            print()
            
        except KeyboardInterrupt:
            print("\n\nSession interrupted.")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.\n")


