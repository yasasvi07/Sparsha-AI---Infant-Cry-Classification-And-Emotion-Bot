"""
Evaluation Script for Emotion-Improvement Driven Chatbot
Demonstrates research methodology and system comparison
"""

from chatbot import EmotionAwareChatbot
from config import Config
import json
import time
from typing import List, Dict
import numpy as np

class ChatbotEvaluator:
    def __init__(self):
        """Initialize evaluator with chatbot instance"""
        self.chatbot = EmotionAwareChatbot()  # Will use config automatically
        self.test_scenarios = self._load_test_scenarios()
    
    def _load_test_scenarios(self) -> List[Dict]:
        """Load predefined test scenarios for evaluation"""
        return [
            {
                "scenario": "User expressing sadness",
                "messages": [
                    "I'm feeling really sad today, nothing seems to be going right",
                    "I just feel like giving up on everything",
                    "Maybe things will get better, but I'm not sure"
                ],
                "expected_strategies": ["empathize", "reframe", "encourage"]
            },
            {
                "scenario": "User expressing anger",
                "messages": [
                    "I'm so angry at my boss, he's being completely unfair",
                    "This is making me even more frustrated",
                    "I guess I need to find a way to deal with this"
                ],
                "expected_strategies": ["calm", "calm", "reframe"]
            },
            {
                "scenario": "User expressing happiness",
                "messages": [
                    "I got the job I wanted! I'm so excited",
                    "This is the best day ever",
                    "I can't wait to start this new chapter"
                ],
                "expected_strategies": ["celebrate", "celebrate", "celebrate"]
            },
            {
                "scenario": "Mixed emotions conversation",
                "messages": [
                    "I'm nervous about my presentation tomorrow",
                    "Actually, I'm feeling a bit more confident now",
                    "Thanks for helping me feel better about this"
                ],
                "expected_strategies": ["calm", "encourage", "celebrate"]
            }
        ]
    
    def run_scenario_evaluation(self, scenario: Dict) -> Dict:
        """Run evaluation on a single scenario"""
        print(f"\n🧪 Testing Scenario: {scenario['scenario']}")
        print("-" * 50)
        
        # Reset chatbot for clean test
        self.chatbot.reset_conversation()
        
        results = {
            "scenario_name": scenario["scenario"],
            "messages": [],
            "strategies_used": [],
            "emotions_detected": [],
            "improvements": [],
            "total_improvement": 0.0,
            "strategy_accuracy": 0.0
        }
        
        for i, message in enumerate(scenario["messages"]):
            print(f"User: {message}")
            
            # Process message
            result = self.chatbot.process_message(message)
            
            print(f"Bot: {result['response']}")
            print(f"Strategy: {result['strategy_used']} | Emotion: {result['detected_emotion']} | Confidence: {result['confidence']:.3f}")
            
            if result['improvement_score'] is not None:
                print(f"Improvement: {result['improvement_score']:+.3f}")
                results["improvements"].append(result['improvement_score'])
            
            # Store results
            results["messages"].append({
                "user_message": message,
                "bot_response": result['response'],
                "detected_emotion": result['detected_emotion'],
                "strategy_used": result['strategy_used'],
                "improvement_score": result['improvement_score']
            })
            
            results["strategies_used"].append(result['strategy_used'])
            results["emotions_detected"].append(result['detected_emotion'])
            
            print()
            time.sleep(1)  # Avoid API rate limits
        
        # Calculate metrics
        if results["improvements"]:
            results["total_improvement"] = sum(results["improvements"])
            results["average_improvement"] = np.mean(results["improvements"])
        
        # Calculate strategy accuracy (how well strategies match expected)
        expected_strategies = scenario.get("expected_strategies", [])
        if expected_strategies:
            correct_strategies = sum(
                1 for i, strategy in enumerate(results["strategies_used"])
                if i < len(expected_strategies) and strategy == expected_strategies[i]
            )
            results["strategy_accuracy"] = correct_strategies / len(expected_strategies)
        
        return results
    
    def run_full_evaluation(self) -> Dict:
        """Run evaluation on all test scenarios"""
        print("🔬 Starting Comprehensive Chatbot Evaluation")
        print("=" * 60)
        
        all_results = {
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "scenarios": [],
            "overall_metrics": {}
        }
        
        total_improvements = []
        total_strategy_accuracy = []
        
        for scenario in self.test_scenarios:
            scenario_result = self.run_scenario_evaluation(scenario)
            all_results["scenarios"].append(scenario_result)
            
            if scenario_result["improvements"]:
                total_improvements.extend(scenario_result["improvements"])
            
            if scenario_result["strategy_accuracy"] > 0:
                total_strategy_accuracy.append(scenario_result["strategy_accuracy"])
        
        # Calculate overall metrics
        if total_improvements:
            all_results["overall_metrics"] = {
                "total_interactions": len(total_improvements),
                "average_improvement": np.mean(total_improvements),
                "improvement_std": np.std(total_improvements),
                "positive_improvements": sum(1 for imp in total_improvements if imp > 0),
                "success_rate": (sum(1 for imp in total_improvements if imp > 0) / len(total_improvements)) * 100,
                "best_improvement": max(total_improvements),
                "worst_improvement": min(total_improvements)
            }
        
        if total_strategy_accuracy:
            all_results["overall_metrics"]["average_strategy_accuracy"] = np.mean(total_strategy_accuracy)
        
        # Get system-wide metrics
        system_summary = self.chatbot.get_conversation_summary()
        all_results["system_summary"] = system_summary
        
        return all_results
    
    def print_evaluation_summary(self, results: Dict):
        """Print comprehensive evaluation summary"""
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)
        
        metrics = results.get("overall_metrics", {})
        
        print(f"Total Test Interactions: {metrics.get('total_interactions', 0)}")
        print(f"Average Improvement: {metrics.get('average_improvement', 0):.3f}")
        print(f"Success Rate: {metrics.get('success_rate', 0):.1f}%")
        print(f"Strategy Accuracy: {metrics.get('average_strategy_accuracy', 0):.1%}")
        
        print(f"\nBest Improvement: {metrics.get('best_improvement', 0):+.3f}")
        print(f"Worst Improvement: {metrics.get('worst_improvement', 0):+.3f}")
        print(f"Improvement Std Dev: {metrics.get('improvement_std', 0):.3f}")
        
        print("\n📈 Scenario Results:")
        for scenario in results["scenarios"]:
            print(f"  {scenario['scenario_name']}:")
            print(f"    Avg Improvement: {scenario.get('average_improvement', 0):+.3f}")
            print(f"    Strategy Accuracy: {scenario['strategy_accuracy']:.1%}")
        
        print("\n🎯 Strategy Effectiveness:")
        strategy_effectiveness = results["system_summary"]["strategy_effectiveness"]
        for strategy, data in strategy_effectiveness.items():
            if data['usage_count'] > 0:
                print(f"  {strategy.title()}: {data['average_improvement']:+.3f} (used {data['usage_count']} times)")
        
        print("=" * 60)
    
    def export_results(self, results: Dict, filename: str = None):
        """Export evaluation results to JSON file"""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_results_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Evaluation results exported to: {filename}")

def main():
    """Run evaluation script"""
    print("🔬 Emotion-Improvement Driven Chatbot Evaluation")
    print("This script demonstrates the research methodology and system performance")
    print("🔗 Using Grok API for authentic conversational responses")
    print()
    
    # Initialize evaluator
    try:
        evaluator = ChatbotEvaluator()  # Will use config automatically
        
        # Run evaluation
        results = evaluator.run_full_evaluation()
        
        # Print summary
        evaluator.print_evaluation_summary(results)
        
        # Export results
        evaluator.export_results(results)
        
        print("\n✅ Evaluation completed successfully!")
        print("This data can be used for:")
        print("  - BTech project report")
        print("  - Research paper publication")
        print("  - System performance analysis")
        print("  - Strategy optimization")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        print("Please check your API key in config.py and internet connection")

if __name__ == "__main__":
    main()