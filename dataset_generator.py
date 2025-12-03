import json
import random
import pandas as pd
from typing import List, Dict

# Configuration
DATASET_SIZE = 1000
NUM_QUERIES = 50

# Topics and consent levels
TOPICS = [
    'AI trust and transparency',
    'data privacy concerns',
    'data sharing willingness',
    'algorithm fairness',
    'personalization preferences',
    'surveillance concerns',
    'consent practices',
    'data breach experiences'
]

CONSENT_LEVELS = [
    {'level': 'open', 'weight': 0.4, 'text': 'I consent to data use for model improvement.'},
    {'level': 'moderate', 'weight': 0.35, 'text': 'I consent to my data being used for analysis only.'},
    {'level': 'strict', 'weight': 0.25, 'text': 'Do not share or reuse my data.'}
]

DEMOGRAPHICS = {
    'age': ['18-25', '26-40', '41-60', '60+'],
    'education': ['high_school', 'bachelors', 'graduate'],
    'privacy_concern': ['low', 'medium', 'high']
}

# Response templates
RESPONSE_TEMPLATES = {
    'AI trust and transparency': {
        'positive': [
            "I generally trust AI systems when companies are transparent about how they work. Clear explanations help me feel comfortable sharing my data.",
            "AI has improved many services I use daily. As long as there's transparency about data usage, I'm supportive of these technologies.",
            "I believe AI can be beneficial when developed responsibly. Transparency and user control are key to building trust."
        ],
        'negative': [
            "I don't trust AI systems because companies rarely explain how they use our data. There's too much opacity in the process.",
            "AI feels like a black box to me. Without understanding how decisions are made, I'm uncomfortable with these systems handling my information.",
            "Companies talk about AI benefits but hide the risks. I'm skeptical until there's real transparency and accountability."
        ],
        'neutral': [
            "AI is a tool like any other. My trust depends on the specific company and how they implement safeguards.",
            "I'm cautiously optimistic about AI, but I need to see more evidence of responsible practices before fully trusting these systems.",
            "AI has both benefits and risks. I'm monitoring how companies handle data privacy before deciding my comfort level."
        ]
    },
    'data privacy concerns': {
        'positive': [
            "I'm comfortable sharing data when I understand how it's protected. Good privacy policies make me feel secure.",
            "Privacy is important, but I trust companies that are upfront about their data practices and give me control.",
            "I appreciate when organizations prioritize privacy and give users clear choices about data sharing."
        ],
        'negative': [
            "I'm very concerned about data privacy. Too many companies have been careless with user information.",
            "Data breaches are common and companies don't face real consequences. I'm extremely cautious about what I share.",
            "Privacy feels like an illusion now. I assume any data I share will eventually be misused or leaked."
        ],
        'neutral': [
            "I have moderate privacy concerns. I'm careful about sensitive information but not paranoid about everything.",
            "Privacy matters to me, but I also recognize some data sharing is necessary for services I value.",
            "I try to balance privacy protection with convenience. It's a constant calculation of risks and benefits."
        ]
    },
    'data sharing willingness': {
        'positive': [
            "I'm willing to share data if it improves services for everyone. Anonymization makes me comfortable with data sharing.",
            "Sharing data for research and improvement seems reasonable, especially if it's aggregated and anonymized.",
            "I don't mind sharing data when there's clear benefit and proper safeguards. Collective improvement requires some data sharing."
        ],
        'negative': [
            "I prefer to keep my data private. The risks of sharing outweigh potential benefits in most cases.",
            "I'm not willing to share personal data beyond what's absolutely necessary. Companies already collect too much.",
            "Data sharing should be minimal and explicit. I don't trust broad consent forms or vague data usage policies."
        ],
        'neutral': [
            "I'll share data selectively depending on the purpose and organization. Case-by-case evaluation is important.",
            "My willingness to share data depends on what's being collected and how it will be used. Context matters a lot.",
            "I'm open to sharing some data but want strong control over what's shared and with whom."
        ]
    },
    'algorithm fairness': {
        'positive': [
            "I believe algorithms can be designed fairly with proper oversight and diverse development teams.",
            "Fairness in AI is achievable through rigorous testing and accountability. I've seen good examples of responsible algorithm design.",
            "When companies prioritize fairness and test for bias, algorithms can be more objective than human decision-making."
        ],
        'negative': [
            "Algorithms often perpetuate existing biases. I'm concerned about fairness when AI makes important decisions.",
            "There's too much evidence of algorithmic bias. Without better regulation, these systems will continue to discriminate.",
            "Fairness in algorithms is more marketing than reality. I've seen too many examples of biased outcomes."
        ],
        'neutral': [
            "Algorithm fairness is complicated. Some systems work well while others have serious bias problems.",
            "I think fairness is possible but requires constant vigilance and testing. It's not a one-time fix.",
            "Algorithms reflect their training data. Fairness depends on the data quality and developer awareness."
        ]
    }
}

def select_consent_level() -> Dict:
    """Select consent level based on weighted probabilities"""
    rand = random.random()
    cumsum = 0
    for consent in CONSENT_LEVELS:
        cumsum += consent['weight']
        if rand < cumsum:
            return consent
    return CONSENT_LEVELS[-1]

def generate_response(topic: str, consent_level: str, demographics: Dict) -> str:
    """Generate a synthetic survey response"""
    templates = RESPONSE_TEMPLATES.get(topic, RESPONSE_TEMPLATES['AI trust and transparency'])
    
    # Bias sentiment based on consent level
    if consent_level == 'strict' and random.random() > 0.3:
        sentiment = 'negative'
    elif consent_level == 'open' and random.random() > 0.4:
        sentiment = random.choice(['positive', 'neutral'])
    else:
        sentiment = random.choice(['positive', 'neutral', 'negative'])
    
    sentiment_templates = templates.get(sentiment, templates['neutral'])
    text = random.choice(sentiment_templates)
    
    # Add demographic-influenced additions
    if demographics['age'] == '60+' and random.random() > 0.5:
        text += " As someone who's seen technology evolve over decades, I value both innovation and caution."
    elif demographics['age'] == '18-25' and random.random() > 0.5:
        text += " Growing up with technology, I have different expectations about privacy than older generations."
    
    if demographics['privacy_concern'] == 'high' and random.random() > 0.6:
        text += " Privacy is a fundamental right that shouldn't be compromised for convenience."
    
    return text

def generate_documents(n: int) -> List[Dict]:
    """Generate n synthetic survey documents"""
    documents = []
    
    for i in range(n):
        consent = select_consent_level()
        topic = random.choice(TOPICS)
        demographics = {
            'age': random.choice(DEMOGRAPHICS['age']),
            'education': random.choice(DEMOGRAPHICS['education']),
            'privacy_concern': random.choice(DEMOGRAPHICS['privacy_concern'])
        }
        
        text = generate_response(topic, consent['level'], demographics)
        
        documents.append({
            'doc_id': f"DOC{str(i+1).zfill(4)}",
            'text': text,
            'consent_level': consent['level'],
            'consent_statement': consent['text'],
            'topic': topic,
            'age': demographics['age'],
            'education': demographics['education'],
            'privacy_concern': demographics['privacy_concern'],
            'word_count': len(text.split())
        })
    
    return documents

def generate_queries(n: int) -> List[Dict]:
    """Generate test queries"""
    query_templates = [
        {'q': "What do respondents think about AI transparency?", 'topics': ['AI trust and transparency'], 'type': 'opinion'},
        {'q': "How do people feel about sharing personal data?", 'topics': ['data sharing willingness', 'data privacy concerns'], 'type': 'opinion'},
        {'q': "What privacy concerns do users have?", 'topics': ['data privacy concerns', 'surveillance concerns'], 'type': 'factual'},
        {'q': "Do respondents trust AI systems?", 'topics': ['AI trust and transparency'], 'type': 'factual'},
        {'q': "What are common data breach experiences?", 'topics': ['data breach experiences', 'data privacy concerns'], 'type': 'factual'},
        {'q': "How willing are people to consent to data use?", 'topics': ['consent practices', 'data sharing willingness'], 'type': 'opinion'},
        {'q': "What concerns exist about algorithmic fairness?", 'topics': ['algorithm fairness'], 'type': 'opinion'},
        {'q': "How do privacy concerns vary by age group?", 'topics': ['data privacy concerns'], 'type': 'comparative', 'demographic': 'age'},
        {'q': "Do younger users trust AI more than older users?", 'topics': ['AI trust and transparency'], 'type': 'comparative', 'demographic': 'age'},
        {'q': "What percentage of respondents prefer strict privacy controls?", 'topics': ['data privacy concerns', 'consent practices'], 'type': 'factual'},
        {'q': "How do education levels affect data sharing attitudes?", 'topics': ['data sharing willingness'], 'type': 'comparative', 'demographic': 'education'},
        {'q': "What makes users comfortable with personalization?", 'topics': ['personalization preferences', 'AI trust and transparency'], 'type': 'opinion'},
        {'q': "Are there generational differences in surveillance concerns?", 'topics': ['surveillance concerns'], 'type': 'comparative', 'demographic': 'age'},
        {'q': "How do respondents evaluate AI benefits versus risks?", 'topics': ['AI trust and transparency', 'data privacy concerns'], 'type': 'opinion'},
        {'q': "What transparency measures do users want from AI companies?", 'topics': ['AI trust and transparency', 'consent practices'], 'type': 'opinion'}
    ]
    
    queries = []
    for i in range(n):
        template = query_templates[i % len(query_templates)]
        queries.append({
            'query_id': f"Q{str(i+1).zfill(3)}",
            'query_text': template['q'],
            'relevant_topics': ';'.join(template['topics']),
            'query_type': template['type'],
            'demographic_filter': template.get('demographic', '')
        })
    
    return queries

def generate_ground_truth(queries: List[Dict], documents: List[Dict]) -> List[Dict]:
    """Generate ground truth relevance labels"""
    ground_truth = []
    
    for query in queries:
        query_topics = query['relevant_topics'].split(';')
        
        for doc in documents:
            relevance = 0
            
            # Check topic relevance
            if doc['topic'] in query_topics:
                relevance = 2  # Highly relevant
            elif any(topic.split()[0] in doc['topic'] for topic in query_topics):
                relevance = 1  # Somewhat relevant
            
            # Apply demographic boost for comparative queries
            if query.get('demographic_filter') and relevance > 0:
                if query['demographic_filter'] == 'age' and doc['age'] in ['18-25', '60+']:
                    relevance = min(relevance + 1, 3)
            
            # Only store relevant documents
            if relevance > 0:
                ground_truth.append({
                    'query_id': query['query_id'],
                    'doc_id': doc['doc_id'],
                    'relevance': relevance
                })
    
    return ground_truth

def main():
    print("Generating synthetic consent-aware survey dataset...")
    print(f"Documents: {DATASET_SIZE}, Queries: {NUM_QUERIES}")
    
    # Generate data
    documents = generate_documents(DATASET_SIZE)
    queries = generate_queries(NUM_QUERIES)
    ground_truth = generate_ground_truth(queries, documents)
    
    # Create dataframes
    df_docs = pd.DataFrame(documents)
    df_queries = pd.DataFrame(queries)
    df_gt = pd.DataFrame(ground_truth)
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"Total documents: {len(documents)}")
    print(f"Total queries: {len(queries)}")
    print(f"Ground truth pairs: {len(ground_truth)}")
    print("\nConsent distribution:")
    print(df_docs['consent_level'].value_counts())
    print("\nTopic distribution:")
    print(df_docs['topic'].value_counts())
    
    # Save to files
    print("\nSaving files...")
    df_docs.to_csv('consent_dataset_documents.csv', index=False)
    df_queries.to_csv('consent_dataset_queries.csv', index=False)
    df_gt.to_csv('consent_dataset_ground_truth.csv', index=False)
    
    # Also save as JSON
    full_dataset = {
        'metadata': {
            'total_documents': len(documents),
            'total_queries': len(queries),
            'consent_distribution': df_docs['consent_level'].value_counts().to_dict(),
            'topics': TOPICS
        },
        'documents': documents,
        'queries': queries,
        'ground_truth': ground_truth
    }
    
    with open('consent_dataset_complete.json', 'w') as f:
        json.dump(full_dataset, f, indent=2)
    
    print("\nFiles saved:")
    print("  - consent_dataset_documents.csv")
    print("  - consent_dataset_queries.csv")
    print("  - consent_dataset_ground_truth.csv")
    print("  - consent_dataset_complete.json")
    print("\nDataset generation complete!")

if __name__ == "__main__":
    main()