CXX      ?= g++
CXXFLAGS  = -std=c++20 -Wall -Wextra -Wpedantic -Iinclude -O2
BUILD     = build
OBJ_DIR   = $(BUILD)/obj
NAME      = $(BUILD)/codeclassify

SOURCES = src/dataset.cpp  \
          src/encoder.cpp  \
          src/evaluate.cpp \
          src/help.cpp     \
          src/math.cpp     \
          src/model.cpp    \
          src/train.cpp

HEADERS = include/dataset.hpp  \
          include/encoder.hpp  \
          include/evaluate.hpp \
          include/help.hpp     \
          include/math.hpp     \
          include/model.hpp    \
          include/train.hpp    \
          include/types.hpp

OBJECTS      = $(SOURCES:%.cpp=$(OBJ_DIR)/%.o)
MAIN_OBJECT  = $(OBJ_DIR)/main.o
TEST_OBJECT  = $(OBJ_DIR)/tests/tests.o

.PHONY: all debug test clean fclean re


all: $(NAME)

$(NAME): $(MAIN_OBJECT) $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(MAIN_OBJECT) $(OBJECTS) -o $(NAME)

$(OBJ_DIR)/%.o: %.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@


debug: main.cpp $(SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -g -O0 main.cpp $(SOURCES) -o $(BUILD)/codeclassify-debug


test: $(TEST_OBJECT) $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(TEST_OBJECT) $(OBJECTS) -o $(BUILD)/checks
	./$(BUILD)/checks


clean:
	rm -rf $(OBJ_DIR)

fclean: clean
	rm -rf $(BUILD)

re: fclean all
