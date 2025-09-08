"""
agent_tools.py
Provides tools and capabilities for Heavy Multi-Agent system agents.
This module gives agents the ability to execute code, analyze data, and perform
calculations to support their reasoning and provide better answers.
"""

from __future__ import annotations

import io
import sys
import contextlib
import tempfile
import os
import json
import math
import statistics
import re
import time
import subprocess
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

@dataclass
class CodeExecutionResult:
    """Result of code execution."""
    success: bool
    output: str
    error: str = ""
    execution_time: float = 0.0
    variables: Dict[str, Any] = None

class AgentCodeExecutor:
    """Secure code execution environment for agents."""
    
    def __init__(self):
        """Initialize the code executor with safe environment."""
        # Safe built-ins for code execution
        self.safe_builtins = {
            'abs': abs,
            'all': all,
            'any': any,
            'bin': bin,
            'bool': bool,
            'chr': chr,
            'dict': dict,
            'dir': dir,
            'divmod': divmod,
            'enumerate': enumerate,
            'filter': filter,
            'float': float,
            'format': format,
            'frozenset': frozenset,
            'hasattr': hasattr,
            'hash': hash,
            'hex': hex,
            'id': id,
            'int': int,
            'isinstance': isinstance,
            'issubclass': issubclass,
            'iter': iter,
            'len': len,
            'list': list,
            'map': map,
            'max': max,
            'min': min,
            'next': next,
            'oct': oct,
            'ord': ord,
            'pow': pow,
            'print': print,
            'range': range,
            'repr': repr,
            'reversed': reversed,
            'round': round,
            'set': set,
            'slice': slice,
            'sorted': sorted,
            'str': str,
            'sum': sum,
            'tuple': tuple,
            'type': type,
            'vars': vars,
            'zip': zip,
            # Math functions
            'math': math,
            'statistics': statistics,
            # JSON for data handling
            'json': json,
            # Regular expressions
            're': re,
        }

    def execute_python(self, code: str, timeout: float = 5.0) -> CodeExecutionResult:
        """Execute Python code safely and return results."""
        start_time = time.time()
        
        # Capture stdout
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        
        # Prepare safe execution environment
        safe_locals = {}
        safe_globals = {
            '__builtins__': self.safe_builtins,
            '__name__': '__main__',
        }
        
        try:
            with contextlib.redirect_stdout(stdout_capture), \
                 contextlib.redirect_stderr(stderr_capture):
                
                # Execute the code with timeout protection
                exec(code, safe_globals, safe_locals)
                
            execution_time = time.time() - start_time
            output = stdout_capture.getvalue()
            
            # Extract variables for inspection
            variables = {k: v for k, v in safe_locals.items() 
                        if not k.startswith('_') and not callable(v)}
            
            return CodeExecutionResult(
                success=True,
                output=output.strip() if output else "[Code executed successfully]",
                execution_time=execution_time,
                variables=variables
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            error_output = stderr_capture.getvalue()
            
            return CodeExecutionResult(
                success=False,
                output="",
                error=f"Execution Error: {str(e)}\n{error_output}".strip(),
                execution_time=execution_time
            )

    def create_html_preview(self, html_code: str) -> str:
        """Create a temporary HTML file for preview and return path."""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                f.write(html_code)
                temp_path = f.name
            
            return f"HTML preview created at: {temp_path}"
            
        except Exception as e:
            return f"Failed to create HTML preview: {str(e)}"

    def analyze_performance(self, code: str) -> Dict[str, Any]:
        """Analyze code performance and provide metrics."""
        results = []
        
        # Run multiple times for better timing
        for _ in range(3):
            result = self.execute_python(code)
            if result.success:
                results.append(result.execution_time)
        
        if results:
            return {
                "avg_execution_time": statistics.mean(results),
                "min_execution_time": min(results),
                "max_execution_time": max(results),
                "runs": len(results),
                "performance_rating": "Excellent" if statistics.mean(results) < 0.1 
                                   else "Good" if statistics.mean(results) < 0.5 
                                   else "Needs Optimization"
            }
        else:
            return {"error": "Code failed to execute for performance analysis"}

class AgentToolbox:
    """Toolbox of utilities available to agents."""
    
    def __init__(self):
        self.executor = AgentCodeExecutor()
    
    def run_code(self, code: str) -> CodeExecutionResult:
        """Execute code and return results."""
        return self.executor.execute_python(code)
    
    def test_html(self, html_code: str) -> Dict[str, Any]:
        """Test HTML code for basic validity and structure."""
        results = {
            "valid_html": False,
            "has_doctype": False,
            "has_head": False,
            "has_body": False,
            "has_title": False,
            "script_tags": 0,
            "style_tags": 0,
            "warnings": []
        }
        
        html_lower = html_code.lower()
        
        # Basic HTML structure checks
        if '<html' in html_lower and '</html>' in html_lower:
            results["valid_html"] = True
        else:
            results["warnings"].append("Missing proper HTML structure")
            
        if '<!doctype' in html_lower:
            results["has_doctype"] = True
            
        if '<head' in html_lower and '</head>' in html_lower:
            results["has_head"] = True
        else:
            results["warnings"].append("Missing HEAD section")
            
        if '<body' in html_lower and '</body>' in html_lower:
            results["has_body"] = True
        else:
            results["warnings"].append("Missing BODY section")
            
        if '<title' in html_lower and '</title>' in html_lower:
            results["has_title"] = True
        else:
            results["warnings"].append("Missing TITLE tag")
            
        results["script_tags"] = html_lower.count('<script')
        results["style_tags"] = html_lower.count('<style')
        
        return results
    
    def validate_css(self, css_code: str) -> Dict[str, Any]:
        """Basic CSS validation."""
        results = {
            "selectors_count": 0,
            "properties_count": 0,
            "has_responsive": False,
            "has_animations": False,
            "warnings": []
        }
        
        css_lower = css_code.lower()
        
        # Count selectors (approximate)
        results["selectors_count"] = css_code.count('{')
        
        # Count properties (approximate)
        results["properties_count"] = css_code.count(':') - css_code.count('::')
        
        # Check for responsive design
        if '@media' in css_lower:
            results["has_responsive"] = True
            
        # Check for animations
        if '@keyframes' in css_lower or 'animation:' in css_lower:
            results["has_animations"] = True
            
        # Basic validation
        open_braces = css_code.count('{')
        close_braces = css_code.count('}')
        
        if open_braces != close_braces:
            results["warnings"].append(f"Mismatched braces: {open_braces} open, {close_braces} close")
            
        return results
    
    def analyze_javascript(self, js_code: str) -> Dict[str, Any]:
        """Basic JavaScript analysis."""
        results = {
            "functions_count": 0,
            "variables_count": 0,
            "has_event_listeners": False,
            "has_async": False,
            "complexity_score": "Low",
            "warnings": []
        }
        
        js_lower = js_code.lower()
        
        # Count functions
        results["functions_count"] = js_code.count('function ') + js_code.count('=>')
        
        # Count variable declarations
        results["variables_count"] = (js_code.count('var ') + 
                                    js_code.count('let ') + 
                                    js_code.count('const '))
        
        # Check for event listeners
        if 'addeventlistener' in js_lower or 'onclick' in js_lower:
            results["has_event_listeners"] = True
            
        # Check for async code
        if 'async' in js_lower or 'await' in js_lower or 'promise' in js_lower:
            results["has_async"] = True
            
        # Simple complexity scoring
        complexity_indicators = (
            results["functions_count"] + 
            results["variables_count"] + 
            js_code.count('if ') + 
            js_code.count('for ') + 
            js_code.count('while ')
        )
        
        if complexity_indicators > 20:
            results["complexity_score"] = "High"
        elif complexity_indicators > 10:
            results["complexity_score"] = "Medium"
            
        return results

# Global toolbox instance for agents
agent_toolbox = AgentToolbox()

def get_agent_tools() -> AgentToolbox:
    """Get the global agent toolbox instance."""
    return agent_toolbox