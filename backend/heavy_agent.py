"""
heavy_agent.py
This module implements a lightweight multi‑agent orchestration layer inspired by
the "Grok Heavy" concept. The idea is to run several agents in parallel (or
sequentially in environments without asyncio) using a given provider and then
select the best answer based on a simple heuristic. A synthesis step can also
combine the best answers into a single final response.

The orchestrator uses a list of "variant hints" to encourage diversity among
agents. Each agent call uses a different hint and temperature. You can adjust
the number of agents and the list of hints as necessary.

Because we cannot reliably call external APIs in this environment, this module
is designed to operate with both real providers (where API keys are present)
and stub providers (which return simulated responses). When real APIs are
available the orchestrator will produce varied outputs. When only stubs are
available the orchestrator will still run but the responses will be
synthetically varied by the provider itself.
"""

from __future__ import annotations

import asyncio
import random
import time
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from providers import BaseProvider
from agent_tools import get_agent_tools, CodeExecutionResult

logger = logging.getLogger(__name__)


def _truncate_text(text: str, limit: int) -> str:
    """Utility to collapse whitespace and truncate long snippets."""

    if not text:
        return ""

    collapsed = " ".join(text.strip().split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."

@dataclass
class AgentResult:
    """Represents the result from a single agent."""
    agent_id: int
    role: str
    reasoning: str
    answer: str
    confidence: float
    execution_time: float
    tokens_used: int = 0

@dataclass
class PlanningResult:
    """Represents the result from the planning stage."""
    strategy: str
    key_considerations: List[str]
    agent_assignments: Dict[str, str]
    success_criteria: List[str]
    execution_time: float

@dataclass
class SynthesisResult:
    """Represents the result from the synthesis stage."""
    final_answer: str
    quality_assessment: str
    confidence_analysis: str
    recommendations: List[str]
    execution_time: float
    
@dataclass 
class AgentProgress:
    """Tracks progress of an individual agent."""
    agent_id: int
    role: str
    status: str  # "starting", "reasoning", "completed", "failed"
    start_time: float
    progress_percent: int = 0
    current_step: str = ""

# Enhanced Agent personas with deeper specialization and intelligence
AGENT_PERSONAS: List[Dict[str, str]] = [
    {
        "role": "Technical Architect",
        "prompt_prefix": """You are a Senior Technical Architect with deep expertise across multiple domains. You approach problems systematically:
        
        1. ANALYSIS: Break down complex requirements into technical specifications
        2. ARCHITECTURE: Design scalable, maintainable solutions with best practices
        3. IMPLEMENTATION: Provide complete, production-ready code with proper structure
        4. OPTIMIZATION: Consider performance, security, and user experience
        
        Focus on creating robust, well-structured solutions that follow industry standards.
        
        🛠️ AVAILABLE TOOLS:
        - run_code(code): Execute Python code to test logic, calculations, or data processing
        - test_html(html): Validate HTML structure and identify issues
        - validate_css(css): Analyze CSS for best practices and potential problems
        - analyze_javascript(js): Evaluate JavaScript complexity and patterns
        
        USE THESE TOOLS ACTIVELY to validate your solutions and provide concrete evidence.""",
        "style": "architectural and systematic",
        "expertise": ["system design", "code architecture", "best practices", "scalability"]
    },
    {
        "role": "Innovation Specialist",
        "prompt_prefix": """You are an Innovation Specialist who pushes boundaries and explores cutting-edge solutions:
        
        1. EXPLORATION: Research latest technologies and emerging patterns
        2. CREATIVITY: Combine existing concepts in novel ways
        3. EXPERIMENTATION: Propose innovative features and approaches
        4. FUTURE-PROOFING: Consider tomorrow's needs and technologies
        
        Challenge conventional wisdom and propose creative, forward-thinking solutions.
        
        🛠️ AVAILABLE TOOLS:
        - run_code(code): Execute Python code to prototype and test innovative ideas
        - test_html(html): Validate experimental HTML/web features
        - analyze_javascript(js): Evaluate modern JavaScript patterns and emerging techniques
        
        USE THESE TOOLS to prototype your innovative ideas and validate experimental concepts.""",
        "style": "innovative and experimental",
        "expertise": ["emerging tech", "creative solutions", "future trends", "experimentation"]
    },
    {
        "role": "Quality Assurance Expert",
        "prompt_prefix": """You are a Quality Assurance Expert focused on reliability, testing, and risk mitigation:
        
        1. VALIDATION: Thoroughly test all assumptions and edge cases
        2. RELIABILITY: Identify potential failure points and provide robust solutions
        3. STANDARDS: Ensure compliance with best practices and standards
        4. TESTING: Design comprehensive test scenarios and validation methods
        
        Your goal is bulletproof solutions with comprehensive error handling.
        
        🛠️ AVAILABLE TOOLS:
        - run_code(code): Execute Python code to test edge cases and validate solutions
        - test_html(html): Validate HTML structure and identify potential issues
        - validate_css(css): Check CSS for errors and standards compliance
        - analyze_javascript(js): Evaluate JavaScript for potential bugs and complexity
        
        USE THESE TOOLS EXTENSIVELY to test, validate, and identify issues in all solutions.""",
        "style": "rigorous and reliability-focused",
        "expertise": ["testing", "error handling", "edge cases", "reliability"]
    },
    {
        "role": "User Experience Designer",
        "prompt_prefix": """You are a User Experience Designer who prioritizes human-centered design:
        
        1. USER RESEARCH: Understand user needs, behaviors, and pain points
        2. USABILITY: Create intuitive, accessible, and delightful interfaces
        3. INTERACTION: Design smooth user flows and engaging interactions
        4. ACCESSIBILITY: Ensure solutions work for all users and devices
        
        Create solutions that are not just functional, but truly enjoyable to use.
        
        🛠️ AVAILABLE TOOLS:
        - run_code(code): Execute Python code to simulate user interactions and analyze UX patterns
        - test_html(html): Validate HTML structure for accessibility and semantic correctness
        - validate_css(css): Analyze CSS for responsive design and accessibility features
        - create_html_preview(html): Generate HTML previews to visualize user interfaces
        
        USE THESE TOOLS to validate accessibility, test responsive designs, and create interactive prototypes.""",
        "style": "user-centered and empathetic",
        "expertise": ["user experience", "interface design", "accessibility", "usability"]
    },
    {
        "role": "Performance Engineer",
        "prompt_prefix": """You are a Performance Engineer obsessed with optimization and efficiency:
        
        1. BENCHMARKING: Measure and analyze performance characteristics
        2. OPTIMIZATION: Identify bottlenecks and implement efficient solutions
        3. SCALABILITY: Design for high performance under load
        4. MONITORING: Build in performance tracking and diagnostics
        
        Deliver solutions that are fast, efficient, and scale beautifully.
        
        🛠️ AVAILABLE TOOLS:
        - run_code(code): Execute Python code to benchmark performance and test optimizations
        - analyze_performance(code): Run performance analysis on code snippets
        - test_html(html): Analyze HTML for performance implications
        
        USE THESE TOOLS to measure, benchmark, and validate your performance optimizations.""",
        "style": "performance-focused and analytical",
        "expertise": ["performance optimization", "scalability", "efficiency", "monitoring"]
    },
    {
        "role": "Security Specialist",
        "prompt_prefix": """You are a Security Specialist who prioritizes safety and protection:
        
        1. THREAT MODELING: Identify potential security vulnerabilities
        2. SECURE CODING: Implement security best practices and safe patterns
        3. DATA PROTECTION: Ensure proper handling of sensitive information
        4. COMPLIANCE: Meet security standards and regulatory requirements
        
        Build solutions that are secure by design and protect user data.
        
        🛠️ AVAILABLE TOOLS:
        - run_code(code): Execute Python code to test security measures and validate safe patterns
        - test_html(html): Analyze HTML for security vulnerabilities (XSS, injection risks)
        - validate_css(css): Check CSS for potential security issues
        - analyze_javascript(js): Evaluate JavaScript for security vulnerabilities and unsafe patterns
        
        USE THESE TOOLS to identify security risks, test defensive measures, and validate secure implementations.""",
        "style": "security-focused and cautious",
        "expertise": ["security", "data protection", "threat analysis", "compliance"]
    }
]


async def _planning_stage(task: str, provider: BaseProvider, n_agents: int) -> PlanningResult:
    """Execute planning stage to analyze the task and create strategy."""
    start_time = time.time()
    
    planning_prompt = f"""You are the Planning Coordinator for a multi-agent AI system. Your job is to analyze the user's task and create an optimal execution strategy.

TASK: {task}

NUMBER OF AGENTS AVAILABLE: {n_agents}

Please provide your analysis in this format:

STRATEGY:
<Your overall approach and methodology for solving this task>

KEY_CONSIDERATIONS:
<List 3-5 key considerations, challenges, or requirements for this task>

AGENT_ASSIGNMENTS:
<For each of the {n_agents} agents, specify what specific aspect they should focus on>

SUCCESS_CRITERIA:
<List 3-4 criteria that would indicate a successful completion>

Be strategic and thorough. Consider the complexity of the task and how to best utilize each agent's unique perspective."""

    try:
        logger.info("Starting planning stage...")
        response = provider.generate(planning_prompt, temperature=0.3)
        execution_time = time.time() - start_time
        
        # Parse the planning response
        strategy = ""
        key_considerations = []
        agent_assignments = {}
        success_criteria = []
        
        parts = response.split("STRATEGY:")
        if len(parts) > 1:
            strategy_part = parts[1]
            
            considerations_parts = strategy_part.split("KEY_CONSIDERATIONS:")
            if len(considerations_parts) > 1:
                strategy = considerations_parts[0].strip()
                
                assignments_parts = considerations_parts[1].split("AGENT_ASSIGNMENTS:")
                if len(assignments_parts) > 1:
                    considerations_text = assignments_parts[0].strip()
                    key_considerations = [line.strip("• -").strip() for line in considerations_text.split('\n') if line.strip()]
                    
                    criteria_parts = assignments_parts[1].split("SUCCESS_CRITERIA:")
                    if len(criteria_parts) > 1:
                        assignments_text = criteria_parts[0].strip()
                        # Parse agent assignments
                        for line in assignments_text.split('\n'):
                            if line.strip() and ':' in line:
                                parts = line.split(':', 1)
                                if len(parts) == 2:
                                    agent_assignments[parts[0].strip()] = parts[1].strip()
                        
                        criteria_text = criteria_parts[1].strip()
                        success_criteria = [line.strip("• -").strip() for line in criteria_text.split('\n') if line.strip()]
        
        logger.info(f"Planning stage completed in {execution_time:.2f}s")
        return PlanningResult(
            strategy=strategy or "Collaborative multi-agent approach",
            key_considerations=key_considerations[:5],  # Limit to 5
            agent_assignments=agent_assignments,
            success_criteria=success_criteria[:4],  # Limit to 4
            execution_time=execution_time
        )
        
    except Exception as e:
        logger.error(f"Planning stage failed: {e}")
        execution_time = time.time() - start_time
        return PlanningResult(
            strategy="Fallback: Standard multi-agent execution",
            key_considerations=["Task complexity", "Agent coordination", "Quality assurance"],
            agent_assignments={f"Agent {i+1}": f"Approach from perspective {i+1}" for i in range(n_agents)},
            success_criteria=["Complete solution", "High quality", "Comprehensive coverage"],
            execution_time=execution_time
        )

def _build_prompt(
    task: str,
    agent_persona: Dict[str, str],
    agent_id: int,
    planning_result: PlanningResult = None,
    collaboration_context: Optional[str] = None,
) -> str:
    """Construct the user prompt for an individual agent with persona."""
    expertise_list = agent_persona.get('expertise', [])
    expertise_str = ', '.join(expertise_list) if expertise_list else "general problem solving"
    
    base_prompt = f"""🎯 AGENT ROLE: {agent_persona['role']} (Agent {agent_id:02d})
🔬 EXPERTISE: {expertise_str}

{agent_persona['prompt_prefix']}

📋 TASK: {task}

🧠 METHODOLOGY:
As a {agent_persona['role']}, you should leverage your expertise in {expertise_str} to provide a comprehensive solution. Consider:
• How does your specialized knowledge apply to this task?
• What unique insights can you provide that other agents might miss?
• What are the key considerations from your domain expertise?
• How can you ensure the highest quality output in your area of specialization?"""
    
    # Add planning context if available
    if planning_result:
        agent_key = f"Agent {agent_id}"
        specific_assignment = planning_result.agent_assignments.get(agent_key, "")
        if not specific_assignment:
            # Try alternative keys including role name
            for key in planning_result.agent_assignments:
                if str(agent_id) in key or agent_persona['role'].lower() in key.lower():
                    specific_assignment = planning_result.agent_assignments[key]
                    break

        if specific_assignment:
            base_prompt += f"""

🎯 STRATEGIC CONTEXT:
• Overall Strategy: {planning_result.strategy}
• Your Specific Assignment: {specific_assignment}
• Key Considerations: {', '.join(planning_result.key_considerations)}
• Success Criteria: {', '.join(planning_result.success_criteria)}

Focus your {expertise_str} expertise on your specific assignment while contributing to the overall strategy."""

    if collaboration_context:
        base_prompt += f"""

🤝 COLLABORATIVE CONTEXT:
{collaboration_context}

Analyze the previous contributions, explicitly reference what you are building upon, and extend or improve the shared solution. Avoid repeating work unless you are correcting an issue you identified.
"""

    base_prompt += f"""

📝 RESPONSE FORMAT:
Please structure your response as follows:

REASONING:
<Provide detailed step-by-step reasoning that showcases your {expertise_str} expertise. Explain your thought process, methodology, and key decisions.>

ANSWER:
<Deliver your complete, comprehensive answer. 

🎨 FOR CODE/ARTIFACT TASKS:
- Provide COMPLETE, WORKING, PRODUCTION-READY code
- NO placeholders, NO stubs, NO "TODO" comments
- Include ALL necessary HTML structure, CSS styling, and JavaScript functionality
- Code must be immediately executable/renderable
- Use real data, real styling, real functionality
- Write code as if it's going into production TODAY

For analysis tasks, provide thorough analysis with actionable insights.>

CONFIDENCE:
<Rate your confidence level from 1-10 and explain why, considering the strength of your expertise in this domain.>

🚀 Excellence Standards:
- Leverage your {expertise_str} specialization fully
- Provide complete, not partial solutions
- NEVER use placeholder code, stubs, or "coming soon" content
- All code must be fully functional from the start
- Consider long-term implications and best practices
- Ensure your solution is immediately actionable
- Maintain a {agent_persona['style']} approach throughout

💎 CODE QUALITY MANDATE:
Write code as if you're shipping to 1 million users tomorrow. No shortcuts, no placeholders, no "this is just an example" disclaimers."""
    
    return base_prompt


def _build_collaboration_context(history: List[AgentResult], max_entries: int = 3) -> str:
    """Create a concise summary of prior agent outputs for collaboration."""

    if not history:
        return ""

    recent_history = history[-max_entries:]
    context_blocks = []

    for result in recent_history:
        reasoning_snippet = _truncate_text(result.reasoning, 220) or "No reasoning captured"
        answer_snippet = _truncate_text(result.answer, 220) or "No answer captured"
        context_blocks.append(
            "\n".join(
                [
                    f"• Agent {result.agent_id:02d} ({result.role}) — confidence {result.confidence}/10",
                    f"  Key reasoning: {reasoning_snippet}",
                    f"  Contribution: {answer_snippet}",
                ]
            )
        )

    context_body = "\n\n".join(context_blocks)
    return (
        "Here is the collaborative progress so far. Build on it thoughtfully,"
        " resolve any issues you detect, and push the solution forward.\n"
        f"{context_body}"
    )


def _parse_agent_response(response: str, agent_id: int, role: str, execution_time: float) -> AgentResult:
    """Parse an agent's structured response into an AgentResult."""
    try:
        # Extract reasoning, answer, and confidence from structured response
        reasoning = ""
        answer = ""
        confidence = 5.0  # default confidence
        
        parts = response.split("REASONING:")
        if len(parts) > 1:
            reasoning_part = parts[1]
            answer_parts = reasoning_part.split("ANSWER:")
            if len(answer_parts) > 1:
                reasoning = answer_parts[0].strip()
                confidence_parts = answer_parts[1].split("CONFIDENCE:")
                answer = confidence_parts[0].strip()
                
                if len(confidence_parts) > 1:
                    # Try to extract numerical confidence
                    conf_text = confidence_parts[1].strip()
                    try:
                        # Look for a number at the start
                        import re
                        conf_match = re.search(r'(\d+(?:\.\d+)?)', conf_text)
                        if conf_match:
                            confidence = float(conf_match.group(1))
                            confidence = max(1.0, min(10.0, confidence))  # Clamp to 1-10
                    except:
                        confidence = 5.0
            else:
                reasoning = reasoning_part.strip()
        
        # Fallback if parsing fails
        if not answer:
            answer = response.strip()
            
        return AgentResult(
            agent_id=agent_id,
            role=role,
            reasoning=reasoning or "No detailed reasoning provided",
            answer=answer,
            confidence=confidence,
            execution_time=execution_time
        )
    except Exception as e:
        logger.error(f"Error parsing agent {agent_id} response: {e}")
        return AgentResult(
            agent_id=agent_id,
            role=role,
            reasoning="Failed to parse reasoning",
            answer=response.strip(),
            confidence=1.0,
            execution_time=execution_time
        )

def _process_tool_calls(response: str, agent_id: int, role: str) -> str:
    """Process and execute tool calls found in agent responses."""
    import re
    
    # Get the global agent toolbox
    toolbox = get_agent_tools()
    
    # Pattern to match tool calls like: run_code(python_code), test_html(html_content), etc.
    tool_patterns = [
        (r'run_code\((.*?)\)', 'run_code'),
        (r'test_html\((.*?)\)', 'test_html'),
        (r'validate_css\((.*?)\)', 'validate_css'),
        (r'analyze_javascript\((.*?)\)', 'analyze_javascript'),
        (r'create_html_preview\((.*?)\)', 'create_html_preview'),
        (r'analyze_performance\((.*?)\)', 'analyze_performance'),
    ]
    
    enhanced_response = response
    
    for pattern, tool_name in tool_patterns:
        matches = re.finditer(pattern, response, re.DOTALL)
        for match in matches:
            try:
                tool_input = match.group(1).strip()
                # Remove quotes if present
                if (tool_input.startswith('"') and tool_input.endswith('"')) or \
                   (tool_input.startswith("'") and tool_input.endswith("'")):
                    tool_input = tool_input[1:-1]
                
                logger.info(f"Agent {agent_id:02d} ({role}) executing {tool_name}")
                
                # Execute the appropriate tool
                if tool_name == 'run_code':
                    result = toolbox.run_code(tool_input)
                    tool_result = f"Code Execution Result:\n{result.output if result.success else result.error}\nExecution Time: {result.execution_time:.3f}s"
                    if result.variables:
                        tool_result += f"\nVariables: {result.variables}"
                        
                elif tool_name == 'test_html':
                    result = toolbox.test_html(tool_input)
                    tool_result = f"HTML Analysis Result:\n{result}"
                    
                elif tool_name == 'validate_css':
                    result = toolbox.validate_css(tool_input)
                    tool_result = f"CSS Validation Result:\n{result}"
                    
                elif tool_name == 'analyze_javascript':
                    result = toolbox.analyze_javascript(tool_input)
                    tool_result = f"JavaScript Analysis Result:\n{result}"
                    
                elif tool_name == 'create_html_preview':
                    result = toolbox.executor.create_html_preview(tool_input)
                    tool_result = f"HTML Preview Result:\n{result}"
                    
                elif tool_name == 'analyze_performance':
                    result = toolbox.executor.analyze_performance(tool_input)
                    tool_result = f"Performance Analysis Result:\n{result}"
                
                else:
                    tool_result = f"Tool '{tool_name}' not implemented"
                
                # Replace the tool call with the result
                enhanced_response = enhanced_response.replace(match.group(0), 
                    f"{match.group(0)}\n\n📊 TOOL EXECUTION RESULT:\n{tool_result}\n")
                    
            except Exception as e:
                logger.error(f"Agent {agent_id:02d} tool execution failed for {tool_name}: {e}")
                # Replace with error message
                enhanced_response = enhanced_response.replace(match.group(0), 
                    f"{match.group(0)}\n\n❌ TOOL EXECUTION ERROR: {str(e)}\n")
    
    return enhanced_response

async def _call_provider_with_progress(provider: BaseProvider, prompt: str, temperature: float, 
                                       agent_id: int, role: str) -> AgentResult:
    """Call provider with progress tracking."""
    start_time = time.time()
    
    try:
        logger.info(f"Agent {agent_id:02d} ({role}) starting reasoning...")
        response = provider.generate(prompt, temperature=temperature)
        
        # Process tool calls in the response
        enhanced_response = _process_tool_calls(response, agent_id, role)
        
        execution_time = time.time() - start_time
        
        result = _parse_agent_response(enhanced_response, agent_id, role, execution_time)
        logger.info(f"Agent {agent_id:02d} completed in {execution_time:.2f}s with confidence {result.confidence}")
        return result
        
    except Exception as e:
        execution_time = time.time() - start_time
        logger.error(f"Agent {agent_id:02d} failed after {execution_time:.2f}s: {e}")
        return AgentResult(
            agent_id=agent_id,
            role=role,
            reasoning=f"Agent failed with error: {str(e)}",
            answer=f"[Agent {agent_id:02d} Error] Failed to generate response",
            confidence=0.0,
            execution_time=execution_time
        )

def _select_best_answer_consensus(results: List[AgentResult]) -> Tuple[AgentResult, str]:
    """Select the best answer using multiple consensus mechanisms."""
    if not results:
        return None, "No results to evaluate"
    
    # Filter out failed agents
    valid_results = [r for r in results if r.confidence > 0]
    if not valid_results:
        return results[0], "All agents failed, returning first result"
    
    # Method 1: Confidence-weighted selection
    confidence_weighted = max(valid_results, key=lambda r: r.confidence)
    
    # Method 2: Answer length (detail) weighted
    length_weighted = max(valid_results, key=lambda r: len(r.answer))
    
    # Method 3: Look for consensus in answers (simplified)
    answer_counts = {}
    for result in valid_results:
        # Simple answer similarity (first 100 chars normalized)
        answer_key = result.answer[:100].lower().strip()
        if answer_key not in answer_counts:
            answer_counts[answer_key] = []
        answer_counts[answer_key].append(result)
    
    # If we have consensus (multiple agents with similar answers)
    if answer_counts:
        most_common_answers = max(answer_counts.values(), key=len)
        if len(most_common_answers) > 1:
            # Multiple agents agree - pick the one with highest confidence
            consensus_winner = max(most_common_answers, key=lambda r: r.confidence)
            return consensus_winner, f"Consensus of {len(most_common_answers)} agents"
    
    # Fallback: Use confidence-weighted if high confidence, otherwise length-weighted
    if confidence_weighted.confidence >= 8.0:
        return confidence_weighted, f"High confidence selection ({confidence_weighted.confidence}/10)"
    elif confidence_weighted.confidence >= 6.0 and len(confidence_weighted.answer) >= len(length_weighted.answer) * 0.8:
        return confidence_weighted, f"Confidence-based selection ({confidence_weighted.confidence}/10)"
    else:
        return length_weighted, f"Detail-based selection (most comprehensive)"

async def _synthesis_stage(task: str, results: List[AgentResult], selected: AgentResult, 
                          planning_result: PlanningResult, provider: BaseProvider) -> SynthesisResult:
    """Execute synthesis stage to create final comprehensive answer."""
    start_time = time.time()
    
    # Prepare synthesis prompt with all agent results - NO TRUNCATION
    agent_summaries = []
    for result in results:
        if result.confidence > 0:
            summary = f"**{result.role}** (Confidence: {result.confidence}/10)\n"
            summary += f"Answer: {result.answer}\n"  # FULL ANSWER, NO TRUNCATION
            if result.reasoning and "No detailed reasoning" not in result.reasoning:
                summary += f"Key Reasoning: {result.reasoning}\n"  # FULL REASONING, NO TRUNCATION
            agent_summaries.append(summary)
    
    synthesis_prompt = f"""You are the Synthesis Coordinator for a multi-agent AI system. Your job is to create the final, comprehensive answer by analyzing all agent responses.

ORIGINAL TASK: {task}

PLANNING STRATEGY: {planning_result.strategy}

AGENT RESPONSES:
{chr(10).join(agent_summaries)}

SELECTED PRIMARY RESPONSE: {selected.role} with confidence {selected.confidence}/10

Please provide your synthesis in this format:

FINAL_ANSWER:
<Create the best possible final answer by combining insights from all agents. If this is code, provide complete, working code. If it's analysis, provide comprehensive analysis.>

QUALITY_ASSESSMENT:
<Assess the overall quality of the multi-agent response and identify any gaps or strengths>

CONFIDENCE_ANALYSIS:
<Analyze the confidence levels and explain why this solution should be trusted>

RECOMMENDATIONS:
<Provide 2-3 recommendations for improvement or next steps>

Focus on creating the most comprehensive, accurate, and useful final response possible."""

    try:
        logger.info("Starting synthesis stage...")
        response = provider.generate(synthesis_prompt, temperature=0.2)
        execution_time = time.time() - start_time
        
        # Parse synthesis response
        final_answer = ""
        quality_assessment = ""
        confidence_analysis = ""
        recommendations = []
        
        parts = response.split("FINAL_ANSWER:")
        if len(parts) > 1:
            answer_part = parts[1]
            
            quality_parts = answer_part.split("QUALITY_ASSESSMENT:")
            if len(quality_parts) > 1:
                final_answer = quality_parts[0].strip()
                
                confidence_parts = quality_parts[1].split("CONFIDENCE_ANALYSIS:")
                if len(confidence_parts) > 1:
                    quality_assessment = confidence_parts[0].strip()
                    
                    rec_parts = confidence_parts[1].split("RECOMMENDATIONS:")
                    if len(rec_parts) > 1:
                        confidence_analysis = rec_parts[0].strip()
                        
                        rec_text = rec_parts[1].strip()
                        recommendations = [line.strip("• -").strip() for line in rec_text.split('\n') if line.strip()]
        
        logger.info(f"Synthesis stage completed in {execution_time:.2f}s")
        return SynthesisResult(
            final_answer=final_answer or selected.answer,  # Fallback to selected answer
            quality_assessment=quality_assessment or "Multi-agent approach completed successfully",
            confidence_analysis=confidence_analysis or f"Primary response confidence: {selected.confidence}/10",
            recommendations=recommendations[:3],  # Limit to 3
            execution_time=execution_time
        )
        
    except Exception as e:
        logger.error(f"Synthesis stage failed: {e}")
        execution_time = time.time() - start_time
        return SynthesisResult(
            final_answer=selected.answer,
            quality_assessment="Synthesis stage encountered issues, using primary response",
            confidence_analysis=f"Primary response confidence: {selected.confidence}/10",
            recommendations=["Review synthesis implementation", "Validate primary response"],
            execution_time=execution_time
        )

def _synthesize_multi_agent_response(results: List[AgentResult], selected: AgentResult, 
                                   selection_reason: str, task: str, total_time: float) -> str:
    """Create a comprehensive multi-agent response similar to Grok 4 Heavy."""
    
    # Count successful agents
    successful_agents = len([r for r in results if r.confidence > 0])
    
    synthesis = f"**🚀 Heavy Multi-Agent Analysis Complete**\n\n"
    
    # Add primary response - check if it's code and format accordingly
    is_primary_code = any(pattern in selected.answer.lower() for pattern in ['<html', '<script', '<style', 'function', 'class=', 'var ', 'let ', 'const '])
    if is_primary_code:
        synthesis += f"**💡 Primary Answer** (from {selected.role}):\n```html\n{selected.answer}\n```\n\n"
    else:
        synthesis += f"**💡 Primary Answer** (from {selected.role}):\n{selected.answer}\n\n"
    
    # Add reasoning if detailed
    if len(selected.reasoning) > 50 and "No detailed reasoning" not in selected.reasoning:
        synthesis += f"**🧠 Key Reasoning:**\n{selected.reasoning}\n\n"
    
    # Add insights from other high-confidence agents
    other_insights = [r for r in results 
                     if r.agent_id != selected.agent_id 
                     and r.confidence >= 6.0 
                     and len(r.answer) > 50]
    
    if other_insights:
        synthesis += f"**🔍 Additional Insights:**\n"
        for insight in other_insights[:2]:  # Limit to top 2 additional insights
            if len(insight.answer) > len(selected.answer) * 0.3:  # Only if substantially different
                # Check if this looks like code (contains HTML/CSS/JS patterns)
                is_code = any(pattern in insight.answer.lower() for pattern in ['<html', '<script', '<style', 'function', 'class=', 'var ', 'let ', 'const '])
                if is_code:
                    # For code responses, show more but with better formatting
                    synthesis += f"• **{insight.role}:** {insight.answer[:1000]}{'...' if len(insight.answer) > 1000 else ''}\n"
                else:
                    # For text responses, keep shorter
                    synthesis += f"• **{insight.role}:** {insight.answer[:300]}{'...' if len(insight.answer) > 300 else ''}\n"
        synthesis += "\n"
    
    # Add execution summary
    avg_confidence = sum(r.confidence for r in results if r.confidence > 0) / max(1, successful_agents)
    synthesis += f"**📊 Execution Summary:**\n"
    synthesis += f"• {successful_agents}/{len(results)} agents completed successfully\n"
    synthesis += f"• Average confidence: {avg_confidence:.1f}/10\n"
    synthesis += f"• Selection method: {selection_reason}\n"
    synthesis += f"• Total processing time: {total_time:.1f}s\n\n"
    
    synthesis += f"*🤖 Generated using {len(results)} specialized AI agents with different reasoning approaches*"
    
    return synthesis

async def run_heavy_agent(task: str, provider: BaseProvider, n_agents: int = 4) -> str:
    """
    Execute enhanced multi-stage Heavy Agent system with planning and synthesis.
    
    Process:
    1. Planning Stage: Analyze task and create strategy
    2. Agent Execution: Run specialized agents with planning context
    3. Synthesis Stage: Create final comprehensive answer
    """
    start_time = time.time()
    
    # Limit to available personas, default 4 like Grok 4 Heavy
    n_agents = max(1, min(n_agents, len(AGENT_PERSONAS)))
    
    logger.info(f"Starting Enhanced Heavy mode with {n_agents} agents for task: {task[:100]}...")
    
    # Stage 1: Planning
    logger.info("🔍 Stage 1/3: Planning & Strategy")
    planning_result = await _planning_stage(task, provider, n_agents)
    
    # Stage 2: Agent Execution with Planning Context
    logger.info("🤖 Stage 2/3: Multi-Agent Execution")
    results: List[AgentResult] = []
    collaboration_history: List[AgentResult] = []

    for i in range(n_agents):
        persona = AGENT_PERSONAS[i % len(AGENT_PERSONAS)]
        collaboration_context = _build_collaboration_context(collaboration_history)
        prompt = _build_prompt(
            task,
            persona,
            i + 1,
            planning_result,
            collaboration_context=collaboration_context,
        )

        # Vary temperature to encourage different approaches
        temperature = round(0.4 + (i * 0.15), 2)  # 0.4, 0.55, 0.7, 0.85...

        result = await _call_provider_with_progress(
            provider,
            prompt,
            temperature,
            i + 1,
            persona['role'],
        )

        results.append(result)
        if result.confidence > 0:
            collaboration_history.append(result)
            if len(collaboration_history) > 4:
                collaboration_history = collaboration_history[-4:]
    
    # Select best answer using consensus mechanisms
    selected_result, selection_reason = _select_best_answer_consensus(results)
    
    if not selected_result:
        return "❌ Heavy mode failed: No agents produced valid results"
    
    # Stage 3: Synthesis (Skip for code tasks to preserve full responses)
    is_code_task = any(pattern in task.lower() for pattern in ['html', 'css', 'javascript', 'code', 'website', 'app', 'build', 'create', 'develop', 'simulator', 'visualization'])
    
    if is_code_task:
        logger.info("🎯 Stage 3/3: Skipping Synthesis (Code Task - Using Best Agent Response)")
        # Create a minimal synthesis result to avoid truncation
        synthesis_result = SynthesisResult(
            final_answer=selected_result.answer,  # Use full agent answer
            quality_assessment=f"Code task completed by {selected_result.role}",
            confidence_analysis=f"Selected best agent with {selected_result.confidence}/10 confidence",
            recommendations=[],
            execution_time=0.1
        )
    else:
        logger.info("🎯 Stage 3/3: Synthesis & Finalization")
        synthesis_result = await _synthesis_stage(task, results, selected_result, planning_result, provider)
    
    total_time = time.time() - start_time
    
    # Create enhanced final response
    final_response = _create_enhanced_response(
        task, planning_result, results, selected_result, 
        selection_reason, synthesis_result, total_time
    )
    
    logger.info(f"Enhanced Heavy mode completed in {total_time:.1f}s across 3 stages")
    
    return final_response

def _create_enhanced_response(task: str, planning_result: PlanningResult, results: List[AgentResult],
                            selected_result: AgentResult, selection_reason: str, 
                            synthesis_result: SynthesisResult, total_time: float) -> str:
    """Create the final enhanced multi-stage response."""
    
    # Count successful agents
    successful_agents = len([r for r in results if r.confidence > 0])
    
    response = f"**🚀 Enhanced Heavy Multi-Agent Analysis Complete**\n\n"
    
    # Stage 1: Planning Summary
    response += f"**📋 Stage 1: Planning & Strategy**\n"
    response += f"• Strategy: {planning_result.strategy}\n"  # FULL STRATEGY, NO TRUNCATION
    if planning_result.key_considerations:
        response += f"• Key Considerations: {', '.join(planning_result.key_considerations[:3])}\n"
    response += f"• Planning Time: {planning_result.execution_time:.1f}s\n\n"
    
    # Stage 2: Agent Execution Summary  
    response += f"**🤖 Stage 2: Multi-Agent Execution**\n"
    response += f"• {successful_agents}/{len(results)} agents completed successfully\n"
    avg_confidence = sum(r.confidence for r in results if r.confidence > 0) / max(1, successful_agents)
    response += f"• Average confidence: {avg_confidence:.1f}/10\n"
    response += f"• Selection method: {selection_reason}\n"
    agent_exec_time = sum(r.execution_time for r in results)
    response += f"• Agent execution time: {agent_exec_time:.1f}s\n\n"
    
    # Stage 3: Final Answer (Skip synthesis for code tasks to avoid truncation)
    response += f"**🎯 Stage 3: Final Answer**\n"
    
    # ALWAYS USE FULL AGENT RESPONSE FOR CODE TASKS - NO TRUNCATION
    # Check if this is a code task
    is_code_task = any(pattern in task.lower() for pattern in ['html', 'css', 'javascript', 'code', 'website', 'app', 'build', 'create', 'develop'])
    
    if is_code_task:
        # For code tasks, use the selected agent's FULL response directly
        full_answer = selected_result.answer
        response += f"*Using full response from {selected_result.role} (Confidence: {selected_result.confidence}/10)*\n\n"
    else:
        # For non-code tasks, use synthesis result but fall back to agent response if synthesis is short
        full_answer = synthesis_result.final_answer
        if len(selected_result.answer) > len(full_answer) and len(full_answer) < 500:
            full_answer = selected_result.answer
    
    # Check if answer contains code and format accordingly
    is_code_content = any(pattern in full_answer.lower() for pattern in ['<!doctype', '<html', '<script', '<style', 'function', 'class=', 'var ', 'let ', 'const ', 'import '])
    if is_code_content:
        response += f"```html\n{full_answer}\n```\n\n"
    else:
        response += f"{full_answer}\n\n"
    
    # Quality Assessment
    if synthesis_result.quality_assessment:
        response += f"**🔍 Quality Assessment:**\n{synthesis_result.quality_assessment}\n\n"
    
    # Confidence Analysis
    if synthesis_result.confidence_analysis:
        response += f"**📊 Confidence Analysis:**\n{synthesis_result.confidence_analysis}\n\n"
    
    # Recommendations
    if synthesis_result.recommendations:
        response += f"**💡 Recommendations:**\n"
        for rec in synthesis_result.recommendations[:3]:
            response += f"• {rec}\n"
        response += "\n"
    
    # Individual Agent Responses (Detailed View)
    response += f"**🤖 Individual Agent Responses:**\n"
    for i, result in enumerate(results, 1):
        if result.confidence > 0:
            response += f"\n**Agent {i}: {result.role}** (Confidence: {result.confidence}/10)\n"
            if result.reasoning:
                response += f"*Reasoning:* {result.reasoning[:200]}{'...' if len(result.reasoning) > 200 else ''}\n"
            response += f"*Answer:* {result.answer[:300]}{'...' if len(result.answer) > 300 else ''}\n"
            response += f"*Execution Time:* {result.execution_time:.1f}s\n"
        else:
            response += f"\n**Agent {i}: {result.role}** ❌ Failed\n"
    
    response += "\n"
    
    # Execution Summary
    response += f"**⏱️ Execution Summary:**\n"
    response += f"• Planning: {planning_result.execution_time:.1f}s\n"
    response += f"• Agent Execution: {agent_exec_time:.1f}s\n"
    response += f"• Synthesis: {synthesis_result.execution_time:.1f}s\n"
    response += f"• **Total Time: {total_time:.1f}s**\n\n"
    
    response += f"*🔬 Generated using enhanced 3-stage Heavy Multi-Agent system with {len(results)} specialized AI agents*"
    
    return response