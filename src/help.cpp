#include "help.hpp"

void print_help() {
    std::cout <<
        "CodeClassify guesses the programming language of a question.\n"
        "It knows 4 languages: C#, Java, JavaScript and Python.\n"
        "\n"
        "How to use it:\n"
        "\n"
        "  1. Teach the program (once, takes a few seconds):\n"
        "       ./build/codeclassify train data models/model.txt\n"
        "\n"
        "  2. Check how good it is (optional):\n"
        "       ./build/codeclassify test models/model.txt data\n"
        "\n"
        "  3. Ask it about any question:\n"
        "       ./build/codeclassify predict models/model.txt \"How do I reverse a list in Python?\"\n"
        "\n"
        "What the words mean:\n"
        "  data               folder with the example questions\n"
        "  models/model.txt   file where the trained program is saved\n"
        "\n"
        "All commands:\n"
        "  train   DATA_FOLDER MODEL_FILE   learn from DATA_FOLDER/train, save to MODEL_FILE\n"
        "  test    MODEL_FILE DATA_FOLDER   score MODEL_FILE on DATA_FOLDER/test\n"
        "  predict MODEL_FILE \"question\"    show which language the question is about\n"
        "  help                             show this text\n"
        "\n"
        "Extra settings for train (optional, you can skip them):\n"
        "  ./build/codeclassify train DATA_FOLDER MODEL_FILE [tfidf|bow] [mini|sgd|batch]\n"
        "  tfidf or bow          how words are counted (default: tfidf)\n"
        "  mini, sgd or batch    how the program learns (default: mini)\n";
}

void print_usage() {
    std::cerr <<
        "codeclassify train DATA_FOLDER MODEL_FILE [tfidf|bow] [mini|sgd|batch]\n"
        "codeclassify test MODEL_FILE DATA_FOLDER\n"
        "codeclassify predict MODEL_FILE \"question\"\n"
        "Run 'codeclassify help' for more information.\n";
}
