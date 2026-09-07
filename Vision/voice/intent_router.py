import re

class IntentRouter:
    def __init__(self):
        self.patterns = {
            "STOP": r"\b(stop|halt|pause|quiet|shut up)\b",
            "RESUME": r"\b(resume|continue|unpause)\b",
            "SCENE_QUERY": r"\b(what('s| is) (around|in front of|ahead of) me|describe the scene|what do you see|what am i looking at)\b",
            "COLOR_QUERY": r"\bwhat color\b",
            "LOCATION_QUERY": r"\bwhere is (the|my|a)?\s*(.*?)(?:\?|$)",
            "DISTANCE_QUERY": r"\b(how far|distance to)\b",
            "ACTION_QUERY": r"\bwhat( is|'s) (the |that |this )?(\w+) doing\b",
            "OBJECT_QUERY": r"\bwhat( is|'s) (that|this|it)\b",
            "DOCUMENT_QUERY": r"\b(read this document|read the screen)\b",
            "READ_QUERY": r"\b(read|what does that say|what does the sign say|what is written|what does this label say|what is the room number)\b",
            "CONTINUE_QUERY": r"\b(continue)\b",
            "GENERAL": r".*"
        }
        self.compiled = {k: re.compile(v, re.IGNORECASE) for k, v in self.patterns.items()}

    def route(self, text):
        text = text.lower().strip()
        
        # Check wake word
        has_wake_word = text.startswith("vision") or text.startswith("hey vision")
        
        # Strip wake word if present to match intents naturally
        if has_wake_word:
            text = text.replace("hey vision", "").replace("vision", "").strip()
            # Drop leading punctuation if any
            if text and text[0] in [",", "."]:
                text = text[1:].strip()
                
        # If no wake word is present, we only allow EXACT strict matches for safety
        is_strict_match = False
        if not has_wake_word:
            strict_phrases = ["stop", "pause", "resume", "what is that", "what color is it", "what's around me", "read", "what does that say"]
            if any(phrase in text for phrase in strict_phrases):
                is_strict_match = True
            else:
                # Ignore background chatter completely
                return "IGNORE", {}

        for intent in ["STOP", "RESUME", "SCENE_QUERY", "COLOR_QUERY", "DISTANCE_QUERY", "ACTION_QUERY", "OBJECT_QUERY", "READ_QUERY", "DOCUMENT_QUERY", "CONTINUE_QUERY"]:
            if self.compiled[intent].search(text):
                return intent, {}
                
        loc_match = self.compiled["LOCATION_QUERY"].search(text)
        if loc_match:
            target = loc_match.group(2).strip()
            return "LOCATION_QUERY", {"target": target}
            
        return "GENERAL", {}
