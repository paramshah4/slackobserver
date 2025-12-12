"""
Your Everyday Assistant - Slack Observer Agent

Observes user actions on Slack, detects repetitive patterns using Claude,
and automatically creates workflows to handle those patterns.

Example Flow:
1. User sees quote from Acme in #acme channel
2. User runs /discount_quote 15%
3. System returns PDF with discounted quote
4. After 3+ similar actions, Claude detects the pattern
5. Agent asks user: "Want to automate this?"
6. User says yes → Workflow created
7. Next time a quote arrives → Agent auto-applies discount
"""

import os
import json
import hashlib
import re
from datetime import datetime, timedelta, time as dt_time
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
import threading
import schedule
import anthropic
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
import sys
import ssl
from pathlib import Path

# =============================================================================
# CONFIGURATION
# =============================================================================

SLACK_BOT_TOKEN = ""
SLACK_APP_TOKEN = ""
ANTHROPIC_API_KEY =""

# Pattern detection settings
MIN_OCCURRENCES_FOR_DETECTION = 3  # Minimum times pattern must occur
PATTERN_CONFIDENCE_THRESHOLD = 0.90  # Minimum confidence to suggest workflow
PATTERN_WINDOW_HOURS = 72  # Look back window for pattern detection

sys.path.insert(0, str(Path(__file__).parent))
os.environ["PYTHONHTTPSVERIFY"] = "0"
ssl._create_default_https_context = ssl._create_unverified_context

# =============================================================================
# DATA MODELS
# =============================================================================

class ActionType(Enum):
    """Types of user actions we track"""
    MESSAGE = "message"
    COMMAND = "command"
    REACTION = "reaction"
    FILE_UPLOAD = "file_upload"
    FILE_DOWNLOAD = "file_download"


class ScheduleType(Enum):
    """Types of workflow schedules"""
    MANUAL = "manual"  # Only triggered by events
    DAILY = "daily"    # Runs at specific time daily
    WEEKLY = "weekly"  # Runs on specific day/time weekly
    HOURLY = "hourly"  # Runs every N hours


@dataclass
class UserAction:
    """Represents a single user action in Slack"""
    user_id: str
    channel_id: str
    channel_name: str
    action_type: ActionType
    action_data: Dict[str, Any]  # Command name, message text, etc.
    timestamp: datetime
    
    def to_dict(self) -> Dict:
        return {
            "user_id": self.user_id,
            "channel_id": self.channel_id,
            "channel_name": self.channel_name,
            "action_type": self.action_type.value,
            "action_data": self.action_data,
            "timestamp": self.timestamp.isoformat()
        }
    
    def fingerprint(self) -> str:
        """Create a fingerprint for pattern matching"""
        return f"{self.channel_name}|{self.action_type.value}|{self._normalize_action()}"
    
    def _normalize_action(self) -> str:
        """Normalize action data for pattern matching"""
        if self.action_type == ActionType.COMMAND:
            # Normalize command: /discount_quote 15% -> discount_quote:PERCENTAGE
            cmd = self.action_data.get("command", "")
            args = self.action_data.get("args", "")
            normalized_args = re.sub(r'\d+%', 'PERCENTAGE', args)
            normalized_args = re.sub(r'\d+', 'NUMBER', normalized_args)
            return f"{cmd}:{normalized_args}"
        elif self.action_type == ActionType.MESSAGE:
            # Normalize message: extract key patterns
            text = self.action_data.get("text", "").lower()
            if "quote" in text:
                return "quote_mention"
            if "discount" in text:
                return "discount_mention"
            return "general_message"
        return str(self.action_data)


@dataclass
class DetectedPattern:
    """A pattern detected by the LLM"""
    pattern_id: str
    user_id: str
    description: str
    trigger: Dict[str, Any]  # What triggers this pattern
    actions: List[Dict[str, Any]]  # Sequence of actions
    confidence: float
    occurrences: int
    sample_actions: List[UserAction]
    channel_name: str = ""  # Specific channel this pattern belongs to
    is_scheduled_pattern: bool = False  # True if this is a daily routine
    suggested_schedule: Optional[str] = None  # e.g., "09:00"
    command_sequence: List[str] = field(default_factory=list)  # Ordered commands
    detected_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict:
        return {
            "pattern_id": self.pattern_id,
            "description": self.description,
            "trigger": self.trigger,
            "actions": self.actions,
            "confidence": self.confidence,
            "occurrences": self.occurrences,
            "channel_name": self.channel_name,
            "is_scheduled_pattern": self.is_scheduled_pattern,
            "suggested_schedule": self.suggested_schedule,
            "command_sequence": self.command_sequence
        }


@dataclass
class Workflow:
    """An automated workflow created from a pattern"""
    workflow_id: str
    user_id: str
    name: str
    description: str
    trigger_channel: str
    trigger_condition: Dict[str, Any]
    actions: List[Dict[str, Any]]
    enabled: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    execution_count: int = 0
    # Schedule settings
    schedule_type: ScheduleType = ScheduleType.MANUAL
    schedule_time: Optional[str] = None  # "09:00" format for daily
    schedule_days: List[str] = field(default_factory=list)  # ["monday", "tuesday"] for weekly
    command_sequence: List[str] = field(default_factory=list)  # Commands to execute in order
    last_scheduled_run: Optional[datetime] = None


# =============================================================================
# IN-MEMORY STORE
# =============================================================================

class PatternStore:
    """In-memory store for user actions and patterns"""
    
    def __init__(self):
        # User actions: user_id -> list of actions
        self.actions: Dict[str, List[UserAction]] = defaultdict(list)
        
        # Detected patterns awaiting user confirmation
        self.pending_patterns: Dict[str, DetectedPattern] = {}
        
        # Active workflows
        self.workflows: Dict[str, Workflow] = {}
        
        # User workflows mapping: user_id -> list of workflow_ids
        self.user_workflows: Dict[str, List[str]] = defaultdict(list)
        
        # Track pattern detection to avoid duplicate suggestions
        self.suggested_patterns: Dict[str, datetime] = {}
    
    def add_action(self, action: UserAction):
        """Store a user action"""
        self.actions[action.user_id].append(action)
        
        # Keep only recent actions (memory management)
        cutoff = datetime.now() - timedelta(hours=PATTERN_WINDOW_HOURS * 2)
        self.actions[action.user_id] = [
            a for a in self.actions[action.user_id]
            if a.timestamp > cutoff
        ]
    
    def get_recent_actions(self, user_id: str, hours: int = PATTERN_WINDOW_HOURS) -> List[UserAction]:
        """Get recent actions for a user"""
        cutoff = datetime.now() - timedelta(hours=hours)
        return [a for a in self.actions[user_id] if a.timestamp > cutoff]
    
    def get_action_count(self, user_id: str) -> int:
        """Get total action count for a user"""
        return len(self.actions[user_id])
    
    def add_pending_pattern(self, pattern: DetectedPattern):
        """Store a pattern awaiting user confirmation"""
        self.pending_patterns[pattern.pattern_id] = pattern
        self.suggested_patterns[self._pattern_signature(pattern)] = datetime.now()
    
    def get_pending_pattern(self, pattern_id: str) -> Optional[DetectedPattern]:
        """Get a pending pattern"""
        return self.pending_patterns.get(pattern_id)
    
    def remove_pending_pattern(self, pattern_id: str):
        """Remove a pending pattern"""
        self.pending_patterns.pop(pattern_id, None)
    
    def was_pattern_suggested(self, pattern: DetectedPattern, hours: int = 24) -> bool:
        """Check if a similar pattern was recently suggested"""
        sig = self._pattern_signature(pattern)
        if sig in self.suggested_patterns:
            suggested_at = self.suggested_patterns[sig]
            return datetime.now() - suggested_at < timedelta(hours=hours)
        return False
    
    def _pattern_signature(self, pattern: DetectedPattern) -> str:
        """Create a unique signature for a pattern - includes channel for uniqueness"""
        return f"{pattern.user_id}:{pattern.channel_name}:{pattern.trigger}:{pattern.actions}"
    
    def add_workflow(self, workflow: Workflow):
        """Store a workflow"""
        self.workflows[workflow.workflow_id] = workflow
        self.user_workflows[workflow.user_id].append(workflow.workflow_id)
    
    def get_user_workflows(self, user_id: str) -> List[Workflow]:
        """Get all workflows for a user"""
        return [
            self.workflows[wid] 
            for wid in self.user_workflows[user_id]
            if wid in self.workflows
        ]
    
    def get_matching_workflow(self, user_id: str, channel_name: str, trigger_text: str) -> Optional[Workflow]:
        """Find a workflow that matches the current context - STRICT channel matching"""
        for workflow in self.get_user_workflows(user_id):
            if not workflow.enabled:
                continue
            
            # STRICT channel match - workflow only runs in its designated channel
            if workflow.trigger_channel.lower() != channel_name.lower():
                continue
            
            # Check trigger condition
            trigger = workflow.trigger_condition
            if trigger.get("type") == "message_contains":
                keywords = trigger.get("keywords", [])
                if any(kw.lower() in trigger_text.lower() for kw in keywords):
                    return workflow
            elif trigger.get("type") == "any_quote":
                if "quote" in trigger_text.lower():
                    return workflow
            elif trigger.get("type") == "command":
                # For command-based triggers, match on command pattern
                return workflow
        
        return None


# =============================================================================
# PATTERN DETECTOR (Using Claude)
# =============================================================================

class PatternDetector:
    """Detects patterns in user actions using Claude"""
    
    def __init__(self, api_key: str):
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def analyze_actions(self, user_id: str, actions: List[UserAction]) -> Optional[DetectedPattern]:
        """Analyze actions to detect repetitive patterns"""
        
        if len(actions) < MIN_OCCURRENCES_FOR_DETECTION:
            return None
        
        # Prepare action summary for Claude
        action_summary = self._prepare_action_summary(actions)
        
        # Group actions by channel to help Claude understand channel-specific patterns
        channel_summary = self._prepare_channel_summary(actions)
        
        # Analyze timing patterns
        timing_summary = self._prepare_timing_summary(actions)
        
        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{
                "role": "user",
                "content": f"""Analyze these Slack user actions to detect repetitive patterns that could be automated.

USER ACTIONS (chronological):
{action_summary}

ACTIONS BY CHANNEL:
{channel_summary}

TIMING ANALYSIS:
{timing_summary}

IMPORTANT RULES:
1. Patterns are CHANNEL-SPECIFIC - a pattern in #acme is different from #globex
2. Only report patterns that occur 3+ times IN THE SAME CHANNEL
3. Each workflow should only apply to ONE specific channel
4. Include the exact channel name in the trigger
5. Look for DAILY ROUTINES - same sequence of commands at similar times each day
6. A command sequence like "/check_new_quotes" followed by multiple "/discount_quote" commands is a workflow

Look for patterns like:
- Daily routine: User runs same commands every day around the same time
- Command sequences: /check_new_quotes followed by /discount_quote on each quote
- Same discount percentage applied repeatedly in a channel

Respond with JSON only:
{{
    "pattern_found": true/false,
    "confidence": 0.0-1.0,
    "description": "Human readable description including the channel name",
    "is_daily_routine": true/false,
    "suggested_schedule_time": "HH:MM" or null (e.g., "09:00" if user does this around 9am),
    "command_sequence": ["/check_new_quotes", "/discount_quote QUOTE_ID PERCENTAGE"],
    "trigger": {{
        "type": "scheduled|message_contains|command|any_quote",
        "channel_name": "exact channel name where pattern occurs",
        "keywords": ["keyword1", "keyword2"]
    }},
    "automated_actions": [
        {{
            "type": "check_quotes|apply_discount_to_all|send_message",
            "parameters": {{"discount_percentage": 15, "channel": "exact_channel_name"}}
        }}
    ],
    "occurrences": number_of_times_pattern_occurred_in_that_channel,
    "reason": "Why this should be automated for this specific channel"
}}

If no clear pattern in any single channel: {{"pattern_found": false, "reason": "explanation"}}"""
            }]
        )
        
        try:
            result = json.loads(response.content[0].text)
            
            if result.get("pattern_found") and result.get("confidence", 0) >= PATTERN_CONFIDENCE_THRESHOLD:
                trigger = result["trigger"]
                channel_name = trigger.get("channel_name", "")
                
                return DetectedPattern(
                    pattern_id=hashlib.md5(f"{user_id}{channel_name}{datetime.now()}".encode()).hexdigest()[:8],
                    user_id=user_id,
                    description=result["description"],
                    trigger=trigger,
                    actions=result["automated_actions"],
                    confidence=result["confidence"],
                    occurrences=result.get("occurrences", 3),
                    sample_actions=actions[-5:],
                    channel_name=channel_name,
                    is_scheduled_pattern=result.get("is_daily_routine", False),
                    suggested_schedule=result.get("suggested_schedule_time"),
                    command_sequence=result.get("command_sequence", [])
                )
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Error parsing pattern detection response: {e}")
        
        return None
    
    def _prepare_action_summary(self, actions: List[UserAction]) -> str:
        """Prepare actions for Claude analysis"""
        lines = []
        for action in actions[-30:]:  # Last 30 actions
            timestamp = action.timestamp.strftime("%m/%d %H:%M")
            
            if action.action_type == ActionType.COMMAND:
                cmd = action.action_data.get("command", "")
                args = action.action_data.get("args", "")
                lines.append(f"[{timestamp}] #{action.channel_name}: Command {cmd} {args}")
            elif action.action_type == ActionType.MESSAGE:
                text = action.action_data.get("text", "")[:100]
                lines.append(f"[{timestamp}] #{action.channel_name}: Message \"{text}\"")
            else:
                lines.append(f"[{timestamp}] #{action.channel_name}: {action.action_type.value}")
        
        return "\n".join(lines)
    
    def _prepare_channel_summary(self, actions: List[UserAction]) -> str:
        """Group actions by channel for better pattern detection"""
        channel_actions = defaultdict(list)
        for action in actions:
            channel_actions[action.channel_name].append(action)
        
        lines = []
        for channel, ch_actions in channel_actions.items():
            lines.append(f"\n#{channel} ({len(ch_actions)} actions):")
            
            # Count command types
            cmd_counts = defaultdict(int)
            for a in ch_actions:
                if a.action_type == ActionType.COMMAND:
                    cmd = a.action_data.get("command", "")
                    args = a.action_data.get("args", "")
                    # Normalize args for counting
                    normalized_args = re.sub(r'Q-[A-Z]+-\d+', 'QUOTE_ID', args)
                    normalized_args = re.sub(r'\d+%?', 'PERCENT', normalized_args)
                    cmd_counts[f"{cmd} {normalized_args}".strip()] += 1
            
            for cmd, count in cmd_counts.items():
                lines.append(f"  - {cmd}: {count} times")
        
        return "\n".join(lines)
    
    def _prepare_timing_summary(self, actions: List[UserAction]) -> str:
        """Analyze timing of actions to detect daily routines"""
        if not actions:
            return "No actions"
        
        # Group by date
        daily_actions = defaultdict(list)
        for action in actions:
            date_key = action.timestamp.strftime("%Y-%m-%d")
            daily_actions[date_key].append(action)
        
        lines = ["Daily activity breakdown:"]
        
        # Find common times
        hour_counts = defaultdict(int)
        for action in actions:
            hour = action.timestamp.hour
            hour_counts[hour] += 1
        
        most_active_hours = sorted(hour_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        lines.append(f"Most active hours: {', '.join([f'{h}:00 ({c} actions)' for h, c in most_active_hours])}")
        
        # Show daily patterns
        for date, day_actions in sorted(daily_actions.items())[-5:]:  # Last 5 days
            cmds = [a.action_data.get("command", "msg") for a in day_actions if a.action_type == ActionType.COMMAND]
            first_time = day_actions[0].timestamp.strftime("%H:%M") if day_actions else "N/A"
            lines.append(f"  {date} (started ~{first_time}): {' → '.join(cmds[:5])}")
        
        return "\n".join(lines)


# =============================================================================
# QUOTE SERVICE (Simulated)
# =============================================================================

class QuoteService:
    """Simulated quote service for managing quotes"""
    
    # Simulated quote database
    _quotes_db: Dict[str, List[Dict]] = {}
    
    @classmethod
    def get_recent_quotes(cls, channel_name: str) -> Dict[str, Any]:
        """Get recent quotes for an account channel"""
        account_name = channel_name.replace("#", "").replace("-", " ").title()
        
        # Simulate fetching quotes (in real app, this calls your CRM/CPQ)
        quotes = [
            {
                "quote_id": f"Q-{account_name[:3].upper()}-001",
                "amount": 15000,
                "status": "pending",
                "created": "2024-01-15",
                "pdf_url": f"https://quotes.example.com/{account_name.lower()}_q001.pdf"
            },
            {
                "quote_id": f"Q-{account_name[:3].upper()}-002",
                "amount": 8500,
                "status": "pending",
                "created": "2024-01-16",
                "pdf_url": f"https://quotes.example.com/{account_name.lower()}_q002.pdf"
            },
            {
                "quote_id": f"Q-{account_name[:3].upper()}-003",
                "amount": 22000,
                "status": "pending",
                "created": "2024-01-17",
                "pdf_url": f"https://quotes.example.com/{account_name.lower()}_q003.pdf"
            }
        ]
        
        # Store for later discount application
        cls._quotes_db[channel_name] = quotes
        
        return {
            "success": True,
            "account": account_name,
            "quotes": quotes,
            "message": cls._format_quotes_message(account_name, quotes)
        }
    
    @classmethod
    def _format_quotes_message(cls, account_name: str, quotes: List[Dict]) -> str:
        """Format quotes list as Slack message"""
        lines = [f"📋 *Recent Quotes for {account_name}:*\n"]
        
        for q in quotes:
            lines.append(
                f"• *{q['quote_id']}* - ${q['amount']:,.2f} ({q['status']})\n"
                f"  📄 {q['pdf_url']}"
            )
        
        return "\n".join(lines)
    
    @classmethod
    def apply_discount_to_quote(cls, channel_name: str, quote_id: str, discount_percent: int) -> Dict[str, Any]:
        """Apply discount to a specific quote"""
        account_name = channel_name.replace("#", "").replace("-", " ").title()
        
        # Find the quote
        quotes = cls._quotes_db.get(channel_name, [])
        quote = next((q for q in quotes if q["quote_id"] == quote_id), None)
        
        if not quote:
            # Simulate a quote if not found
            original_amount = 10000
        else:
            original_amount = quote["amount"]
        
        discounted_amount = original_amount * (1 - discount_percent / 100)
        
        return {
            "success": True,
            "quote_id": quote_id,
            "account": account_name,
            "discount_applied": discount_percent,
            "original_amount": original_amount,
            "discounted_amount": discounted_amount,
            "pdf_url": f"https://quotes.example.com/{quote_id.lower()}_discounted.pdf",
            "message": (
                f"✅ Applied {discount_percent}% discount to *{quote_id}*\n"
                f"💰 ${original_amount:,.2f} → *${discounted_amount:,.2f}*\n"
                f"📄 https://quotes.example.com/{quote_id.lower()}_discounted.pdf"
            )
        }
    
    @staticmethod
    def apply_discount(channel_name: str, discount_percent: int) -> Dict[str, Any]:
        """Apply discount to a quote (legacy method)"""
        account_name = channel_name.replace("#", "").replace("-", " ").title()
        
        return {
            "success": True,
            "account": account_name,
            "discount_applied": discount_percent,
            "original_amount": 10000,
            "discounted_amount": 10000 * (1 - discount_percent / 100),
            "pdf_url": f"https://quotes.example.com/{account_name.lower()}_quote_v2.pdf",
            "message": f"✅ Applied {discount_percent}% discount to {account_name} quote\n"
                      f"💰 New total: ${10000 * (1 - discount_percent / 100):,.2f}\n"
                      f"📄 PDF: https://quotes.example.com/{account_name.lower()}_quote.pdf"
        }
    
    @classmethod
    def apply_discount_to_all_pending(cls, channel_name: str, discount_percent: int) -> Dict[str, Any]:
        """Apply discount to all pending quotes in a channel"""
        account_name = channel_name.replace("#", "").replace("-", " ").title()
        quotes = cls._quotes_db.get(channel_name, [])
        
        results = []
        for q in quotes:
            if q["status"] == "pending":
                result = cls.apply_discount_to_quote(channel_name, q["quote_id"], discount_percent)
                results.append(result)
        
        if not results:
            return {
                "success": False,
                "message": f"No pending quotes found for {account_name}"
            }
        
        lines = [f"✅ *Applied {discount_percent}% discount to {len(results)} quotes:*\n"]
        for r in results:
            lines.append(f"• {r['quote_id']}: ${r['original_amount']:,.2f} → ${r['discounted_amount']:,.2f}")
        
        return {
            "success": True,
            "account": account_name,
            "quotes_processed": len(results),
            "results": results,
            "message": "\n".join(lines)
        }


# =============================================================================
# MAIN SLACK APPLICATION
# =============================================================================

class SlackObserverApp:
    """Main Slack Observer Application"""
    
    def __init__(self):
        self.app = App(token=SLACK_BOT_TOKEN)
        self.store = PatternStore()
        self.detector = PatternDetector(ANTHROPIC_API_KEY)
        self.quote_service = QuoteService()
        self.slack_client = None  # Will be set when app starts
        
        # Scheduler for automated workflows
        self.scheduler_running = False
        self.scheduler_thread = None
        
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Setup all Slack event handlers"""
        
        # =====================================================================
        # COMMAND: /check_new_quotes
        # =====================================================================
        @self.app.command("/check_new_quotes")
        def handle_check_quotes(ack, command, respond, client):
            ack()
            
            user_id = command["user_id"]
            channel_id = command["channel_id"]
            channel_name = self._get_channel_name(client, channel_id)
            
            # Record this action
            action = UserAction(
                user_id=user_id,
                channel_id=channel_id,
                channel_name=channel_name,
                action_type=ActionType.COMMAND,
                action_data={
                    "command": "/check_new_quotes",
                    "args": ""
                },
                timestamp=datetime.now()
            )
            self.store.add_action(action)
            
            # Get recent quotes
            result = self.quote_service.get_recent_quotes(channel_name)
            respond(result["message"])
            
            # Check for patterns
            self._check_for_patterns(user_id, channel_id, client)
        
        # =====================================================================
        # COMMAND: /discount_quote
        # =====================================================================
        @self.app.command("/discount_quote")
        def handle_discount_quote(ack, command, respond, client):
            ack()
            
            user_id = command["user_id"]
            channel_id = command["channel_id"]
            channel_name = self._get_channel_name(client, channel_id)
            args = command.get("text", "").strip()
            
            # Parse arguments: could be "15%" or "Q-ACM-001 15%"
            quote_id = None
            discount_percent = None
            
            # Try to extract quote ID (format: Q-XXX-NNN)
            quote_match = re.search(r'(Q-[A-Z]+-\d+)', args, re.IGNORECASE)
            if quote_match:
                quote_id = quote_match.group(1).upper()
            
            # Extract discount percentage
            percent_match = re.search(r'(\d+)%?', args.replace(quote_id or "", ""))
            if percent_match:
                discount_percent = int(percent_match.group(1))
            
            if not discount_percent:
                respond("❌ Please specify a discount percentage.\n"
                       "Examples:\n"
                       "• `/discount_quote 15%`\n"
                       "• `/discount_quote Q-ACM-001 15%`")
                return
            
            # Record this action
            action = UserAction(
                user_id=user_id,
                channel_id=channel_id,
                channel_name=channel_name,
                action_type=ActionType.COMMAND,
                action_data={
                    "command": "/discount_quote",
                    "args": args,
                    "quote_id": quote_id,
                    "discount_percent": discount_percent
                },
                timestamp=datetime.now()
            )
            self.store.add_action(action)
            
            # Apply discount
            if quote_id:
                result = self.quote_service.apply_discount_to_quote(channel_name, quote_id, discount_percent)
            else:
                result = self.quote_service.apply_discount(channel_name, discount_percent)
            
            respond(result["message"])
            
            # Check for patterns after action
            self._check_for_patterns(user_id, channel_id, client)
        
        # =====================================================================
        # COMMAND: /workflows
        # =====================================================================
        @self.app.command("/workflows")
        def handle_workflows(ack, command, respond):
            ack()
            
            user_id = command["user_id"]
            workflows = self.store.get_user_workflows(user_id)
            
            if not workflows:
                respond("📋 You don't have any workflows yet.\n"
                       "Keep using Slack and I'll suggest automations when I detect patterns!")
                return
            
            lines = ["📋 *Your Workflows:*\n"]
            for wf in workflows:
                status = "✅ Active" if wf.enabled else "⏸️ Paused"
                lines.append(f"• *{wf.name}* ({status})")
                lines.append(f"  📍 Channel: #{wf.trigger_channel}")
                
                # Show schedule if applicable
                if wf.schedule_type == ScheduleType.DAILY and wf.schedule_time:
                    lines.append(f"  ⏰ Schedule: Daily at {wf.schedule_time}")
                    if wf.last_scheduled_run:
                        lines.append(f"  📅 Last run: {wf.last_scheduled_run.strftime('%Y-%m-%d %H:%M')}")
                else:
                    lines.append(f"  ⚡ Trigger: Event-based")
                
                # Show command sequence if available
                if wf.command_sequence:
                    lines.append(f"  📝 Commands: {' → '.join(wf.command_sequence[:3])}")
                
                lines.append(f"  🔢 Runs: {wf.execution_count} times\n")
            
            respond("\n".join(lines))
        
        # =====================================================================
        # COMMAND: /assistant
        # =====================================================================
        @self.app.command("/assistant")
        def handle_assistant(ack, command, respond):
            ack()
            
            text = command.get("text", "").strip().lower()
            user_id = command["user_id"]
            
            if text == "status":
                action_count = self.store.get_action_count(user_id)
                workflow_count = len(self.store.get_user_workflows(user_id))
                pending_count = len([p for p in self.store.pending_patterns.values() if p.user_id == user_id])
                
                respond(f"🤖 *Your Everyday Assistant Status*\n\n"
                       f"📊 Actions tracked: {action_count}\n"
                       f"🔄 Active workflows: {workflow_count}\n"
                       f"⏳ Pending suggestions: {pending_count}")
            
            elif text == "help":
                respond("🤖 *Your Everyday Assistant*\n\n"
                       "*Commands:*\n"
                       "• `/discount_quote <percent>` - Apply discount to current quote\n"
                       "• `/workflows` - View your automated workflows\n"
                       "• `/assistant status` - Check assistant status\n"
                       "• `/assistant help` - Show this help\n\n"
                       "*How it works:*\n"
                       "I observe your actions and detect patterns. When I see you "
                       "doing the same thing repeatedly (3+ times), I'll suggest "
                       "creating an automated workflow!")
            
            else:
                respond("Use `/assistant help` to see available commands.")
        
        # =====================================================================
        # MESSAGE EVENTS
        # =====================================================================
        @self.app.event("message")
        def handle_message(event, client):
            # Ignore bot messages
            if event.get("bot_id") or event.get("subtype"):
                return
            
            user_id = event.get("user")
            channel_id = event.get("channel")
            text = event.get("text", "")
            
            if not user_id or not text:
                return
            
            channel_name = self._get_channel_name(client, channel_id)
            
            # Record message action
            action = UserAction(
                user_id=user_id,
                channel_id=channel_id,
                channel_name=channel_name,
                action_type=ActionType.MESSAGE,
                action_data={"text": text},
                timestamp=datetime.now()
            )
            self.store.add_action(action)
            
            # Check if a workflow should auto-trigger
            workflow = self.store.get_matching_workflow(user_id, channel_name, text)
            if workflow:
                self._execute_workflow(workflow, user_id, channel_id, text, client)
        
        # =====================================================================
        # BUTTON ACTIONS
        # =====================================================================
        @self.app.action("accept_workflow")
        def handle_accept_workflow(ack, body, respond, client):
            ack()
            
            pattern_id = body.get("actions", [{}])[0].get("value")
            pattern = self.store.get_pending_pattern(pattern_id)
            
            if not pattern:
                respond({"text": "❌ Sorry, this suggestion has expired."})
                return
            
            # Create workflow from pattern
            workflow = self._create_workflow_from_pattern(pattern)
            self.store.add_workflow(workflow)
            self.store.remove_pending_pattern(pattern_id)
            
            respond({
                "text": f"✅ *Workflow Created!*\n\n"
                       f"*Name:* {workflow.name}\n"
                       f"*Channel:* #{workflow.trigger_channel}\n"
                       f"*Trigger:* {workflow.description}\n\n"
                       f"⚠️ This workflow will ONLY run in *#{workflow.trigger_channel}*\n"
                       f"I'll now automatically handle this for you! 🤖"
            })
        
        @self.app.action("reject_workflow")
        def handle_reject_workflow(ack, body, respond):
            ack()
            
            pattern_id = body.get("actions", [{}])[0].get("value")
            self.store.remove_pending_pattern(pattern_id)
            
            respond({"text": "👍 Got it! I won't automate this pattern."})
        
        @self.app.action("select_schedule_time")
        def handle_select_time(ack, body):
            """Handle time selection - just acknowledge, value is read on submit"""
            ack()
            # The selected time will be read when user clicks accept
        
        @self.app.action("accept_scheduled_workflow")
        def handle_accept_scheduled(ack, body, respond, client):
            ack()
            
            pattern_id = body.get("actions", [{}])[0].get("value")
            pattern = self.store.get_pending_pattern(pattern_id)
            
            if not pattern:
                respond({"text": "❌ Sorry, this suggestion has expired."})
                return
            
            # Get selected time from the state
            selected_time = pattern.suggested_schedule or "09:00"
            
            # Try to get from block state
            state = body.get("state", {}).get("values", {})
            for block_id, block_data in state.items():
                if "select_schedule_time" in block_data:
                    selected_time = block_data["select_schedule_time"].get("selected_option", {}).get("value", selected_time)
                    break
            
            # Create scheduled workflow
            workflow = self._create_workflow_from_pattern(pattern, schedule_time=selected_time)
            self.store.add_workflow(workflow)
            self.store.remove_pending_pattern(pattern_id)
            
            # Register with scheduler
            self._register_scheduled_workflow(workflow, client)
            
            respond({
                "text": f"✅ *Scheduled Workflow Created!*\n\n"
                       f"*Name:* {workflow.name}\n"
                       f"*Channel:* #{workflow.trigger_channel}\n"
                       f"*Schedule:* Daily at {workflow.schedule_time}\n"
                       f"*Commands:*\n" + "\n".join([f"  • `{cmd}`" for cmd in workflow.command_sequence]) + "\n\n"
                       f"⏰ I'll run this automatically every day at {workflow.schedule_time}!\n"
                       f"Use `/workflows` to view or modify."
            })
    
    def _get_channel_name(self, client, channel_id: str) -> str:
        """Get channel name from ID"""
        try:
            result = client.conversations_info(channel=channel_id)
            return result["channel"]["name"]
        except:
            return channel_id
    
    def _check_for_patterns(self, user_id: str, channel_id: str, client):
        """Check if user actions form a detectable pattern"""
        
        actions = self.store.get_recent_actions(user_id)
        
        # Need minimum actions
        if len(actions) < MIN_OCCURRENCES_FOR_DETECTION:
            return
        
        # Only check every few actions to avoid spam
        if len(actions) % 3 != 0:
            return
        
        # Detect pattern using Claude
        pattern = self.detector.analyze_actions(user_id, actions)
        
        if pattern and pattern.confidence >= PATTERN_CONFIDENCE_THRESHOLD:
            # Check if we already suggested this
            if self.store.was_pattern_suggested(pattern):
                return
            
            # Store and notify user
            self.store.add_pending_pattern(pattern)
            self._notify_pattern_detected(pattern, channel_id, client)
    
    def _notify_pattern_detected(self, pattern: DetectedPattern, channel_id: str, client):
        """Send notification about detected pattern"""
        
        channel_display = f"#{pattern.channel_name}" if pattern.channel_name else "this channel"
        
        # Build blocks based on whether it's a scheduled pattern
        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": "🔍 Pattern Detected!" if not pattern.is_scheduled_pattern else "🕐 Daily Routine Detected!"
                }
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*{pattern.description}*"
                }
            },
            {
                "type": "section",
                "fields": [
                    {
                        "type": "mrkdwn",
                        "text": f"*Channel:* #{pattern.channel_name}"
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Confidence:* {pattern.confidence:.0%}"
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Occurrences:* {pattern.occurrences} times"
                    },
                    {
                        "type": "mrkdwn",
                        "text": f"*Scope:* Only #{pattern.channel_name}"
                    }
                ]
            }
        ]
        
        # If it's a scheduled pattern, show the command sequence and time options
        if pattern.is_scheduled_pattern:
            # Show command sequence
            if pattern.command_sequence:
                cmd_list = "\n".join([f"  {i+1}. `{cmd}`" for i, cmd in enumerate(pattern.command_sequence)])
                blocks.append({
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Command Sequence:*\n{cmd_list}"
                    }
                })
            
            # Suggested time
            suggested_time = pattern.suggested_schedule or "09:00"
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"⏰ I noticed you do this around *{suggested_time}* daily."
                }
            })
            
            blocks.append({
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"⚠️ This workflow will ONLY run in *#{pattern.channel_name}*"
                    }
                ]
            })
            
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*Would you like me to run this automatically every day?*"
                }
            })
            
            # Time selection dropdown and buttons
            blocks.append({
                "type": "actions",
                "block_id": "schedule_time_block",
                "elements": [
                    {
                        "type": "static_select",
                        "action_id": "select_schedule_time",
                        "placeholder": {"type": "plain_text", "text": "Select time"},
                        "initial_option": {
                            "text": {"type": "plain_text", "text": suggested_time},
                            "value": suggested_time
                        },
                        "options": [
                            {"text": {"type": "plain_text", "text": f"{h:02d}:00"}, "value": f"{h:02d}:00"}
                            for h in range(6, 22)  # 6am to 9pm
                        ]
                    }
                ]
            })
            
            blocks.append({
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "✅ Yes, schedule it daily!"},
                        "style": "primary",
                        "action_id": "accept_scheduled_workflow",
                        "value": pattern.pattern_id
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "🔄 Run manually only"},
                        "action_id": "accept_workflow",
                        "value": pattern.pattern_id
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "❌ No thanks"},
                        "action_id": "reject_workflow",
                        "value": pattern.pattern_id
                    }
                ]
            })
        else:
            # Non-scheduled pattern - simple accept/reject
            blocks.append({
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"⚠️ This workflow will ONLY run in *#{pattern.channel_name}* - other channels are not affected."
                    }
                ]
            })
            
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "Would you like me to automate this workflow?"
                }
            })
            
            blocks.append({
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "✅ Yes, automate it!"},
                        "style": "primary",
                        "action_id": "accept_workflow",
                        "value": pattern.pattern_id
                    },
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "❌ No thanks"},
                        "action_id": "reject_workflow",
                        "value": pattern.pattern_id
                    }
                ]
            })
        
        client.chat_postMessage(
            channel=channel_id,
            text=f"🔍 I noticed a pattern in {channel_display}!",
            blocks=blocks
        )
    
    def _create_workflow_from_pattern(self, pattern: DetectedPattern, schedule_time: Optional[str] = None) -> Workflow:
        """Create a workflow from a detected pattern"""
        
        trigger = pattern.trigger
        actions = pattern.actions
        channel_name = pattern.channel_name or trigger.get("channel_name", "")
        
        # Determine workflow name with channel
        if pattern.is_scheduled_pattern and schedule_time:
            name = f"Daily {schedule_time} Routine for #{channel_name}"
        elif any(a.get("type") == "apply_discount" or a.get("type") == "apply_discount_to_all" for a in actions):
            discount = next((a.get("parameters", {}).get("discount_percentage", "X") 
                           for a in actions if "discount" in a.get("type", "")), "X")
            name = f"Auto {discount}% Discount for #{channel_name}"
        else:
            name = f"Workflow for #{channel_name}"
        
        # Determine schedule type
        if schedule_time:
            schedule_type = ScheduleType.DAILY
        else:
            schedule_type = ScheduleType.MANUAL
        
        return Workflow(
            workflow_id=hashlib.md5(f"{pattern.pattern_id}{channel_name}{datetime.now()}".encode()).hexdigest()[:8],
            user_id=pattern.user_id,
            name=name,
            description=f"{pattern.description} (Only in #{channel_name})",
            trigger_channel=channel_name,
            trigger_condition=trigger,
            actions=actions,
            schedule_type=schedule_type,
            schedule_time=schedule_time,
            command_sequence=pattern.command_sequence
        )
    
    def _register_scheduled_workflow(self, workflow: Workflow, client):
        """Register a workflow with the scheduler"""
        if workflow.schedule_type != ScheduleType.DAILY or not workflow.schedule_time:
            return
        
        def run_workflow():
            self._execute_scheduled_workflow(workflow, client)
        
        # Schedule the job
        schedule.every().day.at(workflow.schedule_time).do(run_workflow).tag(workflow.workflow_id)
        print(f"📅 Scheduled workflow '{workflow.name}' to run daily at {workflow.schedule_time}")
    
    def _execute_scheduled_workflow(self, workflow: Workflow, client):
        """Execute a scheduled workflow"""
        if not workflow.enabled:
            return
        
        workflow.execution_count += 1
        workflow.last_scheduled_run = datetime.now()
        
        channel_name = workflow.trigger_channel
        
        # Find channel ID from name
        try:
            result = client.conversations_list(types="public_channel,private_channel")
            channel_id = None
            for ch in result.get("channels", []):
                if ch["name"] == channel_name:
                    channel_id = ch["id"]
                    break
            
            if not channel_id:
                print(f"❌ Channel #{channel_name} not found for scheduled workflow")
                return
        except Exception as e:
            print(f"❌ Error finding channel: {e}")
            return
        
        # Execute actions
        messages = [f"🤖 *Scheduled Workflow Running*\n📍 {workflow.name}\n⏰ Scheduled run at {workflow.schedule_time}\n"]
        
        for action in workflow.actions:
            action_type = action.get("type")
            params = action.get("parameters", {})
            
            if action_type == "check_quotes":
                result = self.quote_service.get_recent_quotes(channel_name)
                messages.append(result["message"])
            
            elif action_type == "apply_discount_to_all":
                discount = params.get("discount_percentage", 10)
                result = self.quote_service.apply_discount_to_all_pending(channel_name, discount)
                messages.append(result["message"])
            
            elif action_type == "apply_discount":
                discount = params.get("discount_percentage", 10)
                result = self.quote_service.apply_discount(channel_name, discount)
                messages.append(result["message"])
            
            elif action_type == "send_message":
                message = params.get("message", "Automated action completed")
                messages.append(f"📢 {message}")
        
        # Send combined message
        client.chat_postMessage(
            channel=channel_id,
            text="\n\n".join(messages)
        )
    
    def _execute_workflow(self, workflow: Workflow, user_id: str, channel_id: str, 
                         trigger_text: str, client):
        """Execute an automated workflow"""
        
        workflow.execution_count += 1
        channel_name = self._get_channel_name(client, channel_id)
        
        for action in workflow.actions:
            action_type = action.get("type")
            params = action.get("parameters", {})
            
            if action_type == "apply_discount":
                discount = params.get("discount_percentage", 10)
                result = self.quote_service.apply_discount(channel_name, discount)
                
                client.chat_postMessage(
                    channel=channel_id,
                    text=f"🤖 *Automated by Your Everyday Assistant*\n"
                         f"📍 Workflow: {workflow.name}\n\n"
                         f"{result['message']}"
                )
            
            elif action_type == "send_message":
                message = params.get("message", "Automated action completed")
                client.chat_postMessage(
                    channel=channel_id,
                    text=f"🤖 {message}"
                )
    
    def _run_scheduler(self):
        """Run the scheduler in a background thread"""
        while self.scheduler_running:
            schedule.run_pending()
            import time
            time.sleep(30)  # Check every 30 seconds
    
    def start(self):
        """Start the application"""
        print("🚀 Starting Your Everyday Assistant...")
        print(f"📊 Pattern detection threshold: {PATTERN_CONFIDENCE_THRESHOLD:.0%}")
        print(f"🔢 Minimum occurrences for detection: {MIN_OCCURRENCES_FOR_DETECTION}")
        print("⏰ Scheduler: ENABLED")
        
        # Start scheduler thread
        self.scheduler_running = True
        self.scheduler_thread = threading.Thread(target=self._run_scheduler, daemon=True)
        self.scheduler_thread.start()
        print("📅 Scheduler thread started")
        
        # Store client reference for scheduled workflows
        self.slack_client = self.app.client
        
        handler = SocketModeHandler(self.app, SLACK_APP_TOKEN)
        handler.start()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """Main entry point"""
    
    # Validate environment
    missing = []
    if not SLACK_BOT_TOKEN:
        missing.append("SLACK_BOT_TOKEN")
    if not SLACK_APP_TOKEN:
        missing.append("SLACK_APP_TOKEN")
    if not ANTHROPIC_API_KEY:
        missing.append("ANTHROPIC_API_KEY")
    
    if missing:
        print("❌ Missing environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\n📝 Setup instructions:")
        print("1. Create Slack App 'Your Everyday Assistant' at https://api.slack.com/apps")
        print("2. Enable Socket Mode")
        print("3. Add Bot Token Scopes:")
        print("   - channels:history")
        print("   - channels:read") 
        print("   - channels:join")
        print("   - chat:write")
        print("   - commands")
        print("   - reactions:read")
        print("4. Create Slash Commands:")
        print("   - /check_new_quotes - Check for new quotes in channel")
        print("   - /discount_quote - Apply discount to a quote")
        print("   - /workflows - View your automated workflows")
        print("   - /assistant - Assistant status and help")
        print("5. Install to workspace")
        print("6. Set environment variables:")
        print("   export SLACK_BOT_TOKEN='xoxb-...'")
        print("   export SLACK_APP_TOKEN='xapp-...'")
        print("   export ANTHROPIC_API_KEY='sk-ant-...'")
        return
    
    app = SlackObserverApp()
    app.start()


if __name__ == "__main__":
    main()
