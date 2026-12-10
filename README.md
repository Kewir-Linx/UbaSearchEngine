# UbaSearchEngine
STAGE 2: INDEXING

1. Objective

The objective of this stage was to build an inverted index for the Cranfield document collection to support efficient information retrieval.

2. Implementation

Python was used to implement the indexing process. The Stage 1 text preprocessing functions were reused to tokenize text, remove stopwords and apply stemming.

The implementation involved:

* Loading the 1,400 Cranfield documents.
* Building an inverted index of unique terms.
* Recording document IDs and term positions.
* Calculating term frequency.
* Saving the index in JSON format.
* Reloading the saved index for verification.

3. Results

* Total documents processed: 1,400
* Vocabulary size: 4,709 unique terms.
* Index format: JSON
* Index saving and reloading: Successful.

4. Tools Used

* Python
* NLTK
* JSON
* Cranfield dataset

5. Conclusion

The indexing stage was successfully implemented. The system generated an inverted index containing 4,709 unique terms from 1,400 documents. The saved index was successfully reloaded and verified.