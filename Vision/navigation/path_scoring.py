class PathScorer:
    def __init__(self, config):
        pass
        
    def score(self, obstacle_scores):
        if not obstacle_scores:
            return "UNCERTAIN", 0.0
            
        free_scores = {k: 1.0 - v for k, v in obstacle_scores.items()}
        best_dir = max(free_scores, key=free_scores.get)
        best_score = free_scores[best_dir]
        
        return best_dir, best_score
