from utils.wordnet import wordnet_synset_data, wordnet_word_dataset
from nltk.corpus import wordnet as wn



if __name__ == '__main__':
    
    words = ['Dog', 'Student', 'Car']


    datasets = [wordnet_word_dataset(word) for word in words]
    
    
    for  data in datasets: 
        print(f"process with wordnet dataset : ")
        print(f"{data}" )
        print("\n") 