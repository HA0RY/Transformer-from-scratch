import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import os
import argparse


from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset
from transformer import EncoderModel, DecoderModel, DropoutEncoderModel
from utilities import Utilities


seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

""" Hyperparameters to use for training to roughly match 
the numbers mentioned in the assignment description """
batch_size = 16  # Number of independent sequences  we will process in parallel
block_size = 32  # Maximum context length for predictions
learning_rate = 1e-3  # Learning rate for the optimizer
n_embd = 64  # Embedding dimension
n_head = 2  # Number of attention heads
n_layer = 4  # Number of transformer layers


eval_interval = 100  # How often to evaluate train and test perplexity during training
max_iters = 500 # For language modeling, we can process all the batches for the entire dataset, but that takes a while, so we'll limit it to 500 iterations. For batch size of 16 and block size of  32, this is roughly, this is  500 * 16 * 32 = 256000 tokens, SOTA LMs are trained on trillions of tokens, so this is a very small dataset.
eval_iters = 200  # Number of iterations to evaluate perplexity on the test set


## classifier training hyperparameters. It is a simple 1 hidden layer feedforward network, with input 
## size of 64, hidden size of 50 and output size of 3.

n_input = 64  # Input size for the classifier, should match the embedding size of the transformer
n_hidden = 100  # Hidden size for the classifier
n_output = 3  # Output size for the classifier, we have 3 classes
epochs_CLS = 15 # epochs for classifier training

def load_texts(directory):
    """
    This function loads all texts from the specified directory, ignoring any files with "test" in their name. The text is used for "training" the tokenizer. Since our tokenizer is simple, we don't need to do any training, but we still need to ignore the test data. 
    """

    texts = []
    files = os.listdir(directory)
    for filename in files: 
        if "test" in filename:  ## don't "read test files"
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts



def collate_batch(batch):
    """ Collate a batch of data into a single tensor with padding."""
    data, labels = zip(*batch)  # Separate the data and labels
    # Pad sequences to the fixed length
    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
    padded_sequences = padded_sequences[:, :block_size]  # Truncate if longer
    # Add padding if shorter
    padded_sequences = torch.nn.functional.pad(padded_sequences, (0, max(0, block_size - padded_sequences.shape[1])), "constant", 0)
    labels = torch.stack(labels)  
    return padded_sequences, labels

def compute_classifier_accuracy(classifier, data_loader):
    """ Compute the accuracy of the classifier on the data in data_loader."""
    classifier.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            outputs,_,_ = classifier(X)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == Y).sum().item()
            total_samples += Y.size(0)
        accuracy = (100 * total_correct / total_samples)
        classifier.train()
        return accuracy


def compute_perplexity(decoderLMmodel, data_loader, eval_iters=100):
    """ Compute the perplexity of the decoderLMmodel on the data in data_loader.
    Make sure to use the cross entropy loss for the decoderLMmodel.
    """
    decoderLMmodel.eval()
    losses= []
    total_loss = 0
    for X, Y in data_loader:
        X, Y = X.to(device), Y.to(device)
        _,loss,_ = decoderLMmodel(X, Y) # your model should be computing the cross entropy loss
        losses.append(loss.item())
        total_loss += loss.item()
        if len(losses) >= eval_iters: break


    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()  # Calculate perplexity as exp(mean loss)

    decoderLMmodel.train()
    return perplexity

def encoder_part():

    print("Loading data and creating tokenizer ...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts)) # create a tokenizer from the data
    print("Vocabulary size is", tokenizer.vocab_size)

    train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
    train_CLS_loader = DataLoader(train_CLS_dataset, batch_size=batch_size,collate_fn=collate_batch,shuffle=True)

    test_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/test_CLS.tsv")
    test_CLS_loader = DataLoader(test_CLS_dataset, batch_size=batch_size,collate_fn=collate_batch,shuffle=True)


    model = EncoderModel()
    m = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    # # # Initialize the Utilities class
    utils = Utilities(tokenizer, m)
    # Perform the sanity check
    sentences = ["A captured al Qaeda document describes the terrorists' plan to infiltrate and seize control of the province.","And this cycle of suspicion and discord must end."]
    for i in sentences: 
        utils.sanity_check(i, block_size)
    
     # for the classification  task, you will train for a fixed number of epochs like this:
    for epoch in range(epochs_CLS):
        total_loss = 0  # To accumulate loss over an epoch
        for xb, yb in train_CLS_loader:
            xb, yb = xb.to(device), yb.to(device)

            # CLS training code here
            logits, loss,_ = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)  # Accumulate the loss scaled by batch size

            
            
        avg_loss = total_loss / len(train_CLS_loader.dataset)
        print(f"Epoch {epoch+1}/{epochs_CLS}, Train Loss: {avg_loss:.4f}")
    print("Number of Parameters for Encoder Model is:",sum(p.numel() for p in m.parameters()))
    print("Test Accuracy after Epoch 15 is", compute_classifier_accuracy(m,test_CLS_loader))
    





def decoder_part():

    print("Loading data and creating tokenizer ...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts)) # create a tokenizer from the data
    print("Vocabulary size is", tokenizer.vocab_size)


    inputfile = "speechesdataset/train_LM.txt"
    with open(inputfile, 'r', encoding='utf-8') as f:
        lmtrainText = f.read()


    inputfile1 = "speechesdataset/test_LM_hbush.txt"
    with open(inputfile1, 'r', encoding='utf-8') as f:
        lmtrainText1 = f.read()



    inputfile2 = "speechesdataset/test_LM_obama.txt"
    with open(inputfile2, 'r', encoding='utf-8') as f:
        lmtrainText2 = f.read()


    inputfile3 = "speechesdataset/test_LM_wbush.txt"
    with open(inputfile3, 'r', encoding='utf-8') as f:
        lmtrainText3 = f.read()


    train_LM_dataset = LanguageModelingDataset(tokenizer, lmtrainText,  block_size)
    train_LM_loader = DataLoader(train_LM_dataset, batch_size=batch_size, shuffle=True)

    test_LM_dataset_hbush = LanguageModelingDataset(tokenizer, lmtrainText1,  block_size)
    test_LM_loader_hbush = DataLoader(test_LM_dataset_hbush, batch_size=batch_size, shuffle=True)

    test_LM_dataset_obama = LanguageModelingDataset(tokenizer, lmtrainText2,  block_size)
    test_LM_loader_obama = DataLoader(test_LM_dataset_obama, batch_size=batch_size, shuffle=True)

    test_LM_dataset_wbush = LanguageModelingDataset(tokenizer, lmtrainText3,  block_size)
    test_LM_loader_wbush = DataLoader(test_LM_dataset_wbush, batch_size=batch_size, shuffle=True) 
    

    
    model2 = DecoderModel()
    m2 = model2.to(device)
    optimizer = torch.optim.AdamW(m2.parameters(), lr=learning_rate)

    utils = Utilities(tokenizer, m2)
    # Perform the sanity check
    sentences = ["A captured al Qaeda document describes the terrorists' plan to infiltrate and seize control of the province.","And this cycle of suspicion and discord must end."]
    for i in sentences: 
        utils.sanity_check(i, block_size)

    # for the language modeling task, you will iterate over the training data for a fixed number of iterations like this:
    for i, (xb, yb) in enumerate(train_LM_loader):
        if i >= max_iters:
            break
        xb, yb = xb.to(device), yb.to(device)
        logits, loss,_ = m2(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print("Number of Parameters for Decoder LM Model is:",sum(p.numel() for p in m2.parameters()))
    for i in range(500):
        if (i+1) % 100 == 0:
            print(f"Step {i+1} Train Perplexity: {compute_perplexity(m2, train_LM_loader, eval_iters=i)}")
            print(f"Step {i+1} Obama Perplexity: {compute_perplexity(m2, test_LM_loader_obama, eval_iters=i)}")
            print(f"Step {i+1} H. Bush Perplexity: {compute_perplexity(m2, test_LM_loader_hbush, eval_iters=i)}")
            print(f"Step {i+1} W. Bush Perplexity: {compute_perplexity(m2, test_LM_loader_wbush, eval_iters=i)}")

def third_part():

    print("Loading data and creating tokenizer ...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts)) # create a tokenizer from the data
    print("Vocabulary size is", tokenizer.vocab_size)

    train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
    train_CLS_loader = DataLoader(train_CLS_dataset, batch_size=batch_size,collate_fn=collate_batch,shuffle=True)

    test_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/test_CLS.tsv")
    test_CLS_loader = DataLoader(test_CLS_dataset, batch_size=batch_size,collate_fn=collate_batch,shuffle=True)


    model = DropoutEncoderModel()
    m = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
     # for the classification  task, you will train for a fixed number of epochs like this:
    for epoch in range(80):
        total_loss = 0  # To accumulate loss over an epoch
        for xb, yb in train_CLS_loader:
            xb, yb = xb.to(device), yb.to(device)

            # CLS training code here
            logits, loss,_ = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)  # Accumulate the loss scaled by batch size

            
            
        avg_loss = total_loss / len(train_CLS_loader.dataset)
        print(f"Epoch {epoch+1}/{80}, Train Loss: {avg_loss:.4f}")
    print("Number of Parameters for Encoder Model is:",sum(p.numel() for p in m.parameters()))
    print("Test Accuracy after Epoch 15 is", compute_classifier_accuracy(m,test_CLS_loader))
    



        

def main():
    parser = argparse.ArgumentParser(description='Run parts of the assignment.')
    parser.add_argument('--part', type=str, choices=['part1', 'part2','part3'], required=True, 
                        help='Specify which part to run: part1 for classification, part2 for language modeling.')

    args = parser.parse_args()



    if args.part == 'part1':
        encoder_part()
    elif args.part == 'part2':
        decoder_part()
    elif args.part == 'part3':
        third_part()

if __name__ == "__main__":
    main()