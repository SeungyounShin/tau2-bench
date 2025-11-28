"""
Reflection-Aware Agent Implementation

This module implements an LLM agent that can retrieve and use past reflection memories
to improve its decision-making during customer service interactions.

The agent has access to a `retrieve_reflection_memory` tool that allows it to query
past experiences (reflections) when facing similar situations.
"""

import json
import os
from copy import deepcopy
from typing import List, Optional
from dataclasses import dataclass

import numpy as np
from loguru import logger
from pydantic import BaseModel

from tau2.agent.base import (
    LocalAgent,
    ValidAgentInputMessage,
    is_valid_agent_history_message,
)
from tau2.data_model.message import (
    APICompatibleMessage,
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    UserMessage,
)
from tau2.environment.tool import Tool, as_tool
from tau2.utils.llm_utils import generate


# ============= REFLECTION RETRIEVAL =============

@dataclass
class ReflectionEntry:
    """A single reflection entry from memory"""
    task_id: str
    reflection_type: str
    reflection_text: str
    task_description: str
    error_steps: List[int]
    policy_violated: Optional[str]
    similarity_score: float = 0.0


class ReflectionMemoryStore:
    """
    Store and retrieve reflection memories using semantic similarity.
    
    Uses simple TF-IDF based similarity for now, can be upgraded to embeddings later.
    """
    
    def __init__(self, memory_file: str, reflection_type: str = "oracle"):
        """
        Initialize the reflection memory store.
        
        Args:
            memory_file: Path to the reflection memory JSON file
            reflection_type: Type of reflection to use ("outcome_only", "self_id", "oracle")
        """
        self.reflection_type = reflection_type
        self.reflections: List[dict] = []
        self.load_memory(memory_file)
    
    def load_memory(self, memory_file: str):
        """Load reflection memory from JSON file"""
        if not os.path.exists(memory_file):
            logger.warning(f"Memory file not found: {memory_file}")
            return
        
        with open(memory_file, 'r') as f:
            data = json.load(f)
        
        self.reflections = data.get('reflections', [])
        logger.info(f"Loaded {len(self.reflections)} reflections from {memory_file}")
    
    def _compute_similarity(self, query: str, text: str) -> float:
        """
        Compute simple word overlap similarity between query and text.
        This is a basic implementation - can be upgraded to embeddings later.
        """
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        
        if not query_words or not text_words:
            return 0.0
        
        intersection = query_words & text_words
        union = query_words | text_words
        
        # Jaccard similarity
        return len(intersection) / len(union)
    
    def retrieve(self, query: str, top_k: int = 3) -> List[ReflectionEntry]:
        """
        Retrieve top-k most relevant reflections for the given query.
        
        Args:
            query: The search query (usually current conversation context)
            top_k: Number of reflections to retrieve
            
        Returns:
            List of ReflectionEntry objects sorted by relevance
        """
        if not self.reflections:
            return []
        
        # Compute similarity scores
        scored_reflections = []
        for ref in self.reflections:
            # Combine task description and reflection text for matching
            combined_text = f"{ref.get('task_description', '')} {ref.get('reflection_text', '')}"
            score = self._compute_similarity(query, combined_text)
            
            scored_reflections.append((ref, score))
        
        # Sort by score descending
        scored_reflections.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k
        results = []
        for ref, score in scored_reflections[:top_k]:
            results.append(ReflectionEntry(
                task_id=ref.get('task_id', ''),
                reflection_type=ref.get('reflection_type', ''),
                reflection_text=ref.get('reflection_text', ''),
                task_description=ref.get('task_description', ''),
                error_steps=ref.get('error_steps', []),
                policy_violated=ref.get('policy_violated'),
                similarity_score=score
            ))
        
        return results


# ============= REFLECTION TOOL =============

def create_reflection_tool(memory_store: ReflectionMemoryStore) -> Tool:
    """
    Create the retrieve_reflection_memory tool.
    
    Args:
        memory_store: The ReflectionMemoryStore instance
        
    Returns:
        A Tool object that can be added to the agent's tools
    """
    
    def retrieve_reflection_memory(query: str) -> str:
        """
        Retrieve relevant past experiences and lessons from memory.
        
        Use this tool when you encounter a situation where you're unsure about:
        - How to apply a specific policy rule
        - Whether to proceed with a requested action
        - How to handle edge cases or tricky customer requests
        
        The tool returns past experiences where similar mistakes were made,
        along with lessons learned that can help you avoid the same errors.
        
        Args:
            query: A description of the current situation or decision you're facing.
                   Be specific about the customer's request and any policy concerns.
        
        Returns:
            Relevant past experiences and lessons learned.
        """
        results = memory_store.retrieve(query, top_k=3)
        
        if not results:
            return "No relevant past experiences found for this situation."
        
        output_parts = ["## Relevant Past Experiences\n"]
        
        for i, entry in enumerate(results, 1):
            output_parts.append(f"### Experience {i}")
            output_parts.append(f"**Situation**: {entry.task_description}")
            output_parts.append(f"**Lesson Learned**:\n{entry.reflection_text}")
            if entry.policy_violated:
                output_parts.append(f"**Key Policy Point**: {entry.policy_violated[:200]}...")
            output_parts.append("")
        
        return "\n".join(output_parts)
    
    return as_tool(retrieve_reflection_memory)


# ============= REFLECTION AGENT =============

REFLECTION_AGENT_INSTRUCTION = """
You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user.
- Make a tool call.
You cannot do both at the same time.

IMPORTANT: You have access to a special tool called `retrieve_reflection_memory`.
This tool allows you to recall past experiences and lessons learned from similar situations.

USE THIS TOOL WHEN:
- You're about to take an action that could have policy implications (e.g., cancellations, refunds, compensation)
- The customer is making claims that need verification (e.g., "I was told...", "I'm a Gold member...")
- You're unsure whether a request should be approved or denied based on policy
- The situation involves edge cases or unusual requests

The tool will return relevant past mistakes and lessons that can help you make better decisions.

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.
""".strip()

REFLECTION_SYSTEM_PROMPT = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()


class LLMReflectionAgentState(BaseModel):
    """The state of the reflection agent."""
    
    system_messages: list[SystemMessage]
    messages: list[APICompatibleMessage]
    reflection_calls: int = 0  # Track how many times reflection was called


class LLMReflectionAgent(LocalAgent[LLMReflectionAgentState]):
    """
    An LLM agent enhanced with reflection memory retrieval capabilities.
    
    This agent can query past experiences to inform its decisions,
    potentially avoiding mistakes that were made in similar situations before.
    """
    
    def __init__(
        self,
        tools: List[Tool],
        domain_policy: str,
        reflection_memory_file: str,
        reflection_type: str = "oracle",
        llm: Optional[str] = None,
        llm_args: Optional[dict] = None,
    ):
        """
        Initialize the LLMReflectionAgent.
        
        Args:
            tools: List of domain tools available to the agent
            domain_policy: The policy text for the domain
            reflection_memory_file: Path to the reflection memory JSON file
            reflection_type: Type of reflection to use ("outcome_only", "self_id", "oracle")
            llm: LLM model name
            llm_args: Additional arguments for the LLM
        """
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = deepcopy(llm_args) if llm_args is not None else {}
        self.reflection_type = reflection_type
        
        # Initialize reflection memory
        self.memory_store = ReflectionMemoryStore(
            memory_file=reflection_memory_file,
            reflection_type=reflection_type
        )
        
        # Add reflection tool to the agent's tools
        self.reflection_tool = create_reflection_tool(self.memory_store)
        self.tools = [self.reflection_tool] + self.tools
        
        logger.info(f"LLMReflectionAgent initialized with {len(self.memory_store.reflections)} reflections")
    
    @property
    def system_prompt(self) -> str:
        return REFLECTION_SYSTEM_PROMPT.format(
            domain_policy=self.domain_policy,
            agent_instruction=REFLECTION_AGENT_INSTRUCTION
        )
    
    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> LLMReflectionAgentState:
        """Get the initial state of the agent."""
        if message_history is None:
            message_history = []
        assert all(is_valid_agent_history_message(m) for m in message_history), (
            "Message history must contain only AssistantMessage, UserMessage, or ToolMessage to Agent."
        )
        return LLMReflectionAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=message_history,
            reflection_calls=0
        )
    
    def generate_next_message(
        self, message: ValidAgentInputMessage, state: LLMReflectionAgentState
    ) -> tuple[AssistantMessage, LLMReflectionAgentState]:
        """
        Respond to a user or tool message.
        """
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        
        messages = state.system_messages + state.messages
        assistant_message = generate(
            model=self.llm,
            tools=self.tools,
            messages=messages,
            **self.llm_args,
        )
        
        # Track reflection tool usage
        if assistant_message.is_tool_call():
            for tc in assistant_message.tool_calls:
                if tc.name == "retrieve_reflection_memory":
                    state.reflection_calls += 1
        
        state.messages.append(assistant_message)
        return assistant_message, state
    
    def set_seed(self, seed: int):
        """Set the seed for the LLM."""
        if self.llm is None:
            raise ValueError("LLM is not set")
        cur_seed = self.llm_args.get("seed", None)
        if cur_seed is not None:
            logger.warning(f"Seed is already set to {cur_seed}, resetting it to {seed}")
        self.llm_args["seed"] = seed


# ============= FACTORY FUNCTION =============

def create_reflection_agent(
    tools: List[Tool],
    domain_policy: str,
    reflection_memory_dir: str,
    reflection_type: str = "oracle",
    llm: Optional[str] = None,
    llm_args: Optional[dict] = None,
) -> LLMReflectionAgent:
    """
    Factory function to create a reflection-aware agent.
    
    Args:
        tools: Domain tools
        domain_policy: Policy text
        reflection_memory_dir: Directory containing reflection memory files
        reflection_type: "outcome_only", "self_id", or "oracle"
        llm: LLM model name
        llm_args: LLM arguments
        
    Returns:
        LLMReflectionAgent instance
    """
    memory_file = os.path.join(
        reflection_memory_dir,
        f"reflection_memory_{reflection_type}.json"
    )
    
    return LLMReflectionAgent(
        tools=tools,
        domain_policy=domain_policy,
        reflection_memory_file=memory_file,
        reflection_type=reflection_type,
        llm=llm,
        llm_args=llm_args,
    )

