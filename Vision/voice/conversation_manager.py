class ConversationManager:
    def __init__(self):
        self.last_subject_track_id = None
        self.last_subject_label = None

    def update_subject(self, track_id, label):
        self.last_subject_track_id = track_id
        self.last_subject_label = label

    def resolve_pronoun(self, text):
        pronouns = ["it", "that", "this", "the object", "the one"]
        text_lower = text.lower()
        
        if self.last_subject_label:
            for p in pronouns:
                # Basic replacement if a subject is known
                if p in text_lower:
                    # Note: naive replacement, sufficient for "what color is it?"
                    return text_lower.replace(p, self.last_subject_label)
                    
        return text_lower
